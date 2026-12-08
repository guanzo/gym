//! Starts model servers when the studio has jobs for them and stops them after.
//!
//! A stand-in outside the studio's design, where the user starts the servers
//! (ADR-002): it lets work happen in the studio alone. It polls the studio's
//! REST API, runs one server at a time (the GPU holds one heavy model), and
//! leaves servers it did not start alone.
//!
//! - A job is ready when the jobs it depends on are no longer queued, waiting
//!   or running; the server of the oldest ready job is started with
//!   `just <recipe>` from model_servers/.
//! - A server stops when it has neither running nor ready jobs: after IDLE_S,
//!   or after SWITCH_S when another server has ready jobs.
//! - A server that exits on its own is not restarted for BACKOFF_S; its jobs
//!   keep waiting in the studio. Its output is in ~/.cache/assets-studio/launcher/.
//!   One that exits with EXIT_GPU_BROKEN (a generation broke its CUDA state, the
//!   model is fine) is started again at once.
//! - On exit a busy or loading server is left running, its pid in
//!   ~/.cache/assets-studio/launcher/<server>.pid; the next launcher takes it
//!   over (a restart must not lose a generation in progress).
//!
//!     assets-launcher [--studio http://127.0.0.1:9000]
//!
//! Run from assets_studio/ (model_servers/ is found there, or set
//! LAUNCHER_MODEL_SERVERS). LAUNCHER_{POLL,IDLE,SWITCH,BACKOFF}_S override
//! the timings, for tests.

use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde_json::Value;

/// model_server_sdk.EXIT_GPU_BROKEN
const EXIT_GPU_BROKEN: i32 = 75;

/// Studio server ids (studio.example.toml) and their model_servers/justfile recipes.
const RECIPES: &[(&str, &str)] = &[
    ("qwen_image", "qwen_image"),
    ("birefnet", "birefnet"),
    ("hunyuan3d21", "hunyuan3d21"),
    ("hi3d", "hi3d"),
    ("trellis2_paint", "trellis2_paint"),
    ("rig", "mia"),
    ("skintokens", "skintokens"),
    ("unirig", "unirig"),
    ("motion", "kimodo"),
    ("motion_smplx", "kimodo_smplx"),
    ("mocapanything", "mocapanything"),
    ("gvhmr", "gvhmr"),
    ("gemx", "gemx"),
    ("htd_refine", "htd_refine"),
    ("prompthmr", "prompthmr"),
    ("animation_tools", "animation_tools"),
    ("mule_pipeline", "mule_pipeline"),
    ("sam2", "sam2"),
    ("paint21", "hunyuan_paint21"),
    ("voice", "xtts"),
    ("sound", "stable_audio"),
    ("song", "yue2"),
    ("gemma", "gemma"),
    ("qwen", "qwen"),
    ("video", "wan"),
];

const STOP_GRACE_S: f64 = 30.0;
const STALE_S: f64 = 30.0;
const ACTIVE: [&str; 3] = ["queued", "waiting_model", "running"];

static TERMINATE: AtomicBool = AtomicBool::new(false);

struct Config {
    poll_s: f64,
    idle_s: f64,
    switch_s: f64,
    backoff_s: f64,
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn log(message: &str) {
    let mut now: libc::time_t = 0;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe {
        libc::time(&mut now);
        libc::localtime_r(&now, &mut tm);
    }
    eprintln!(
        "{:02}:{:02}:{:02} {message}",
        tm.tm_hour, tm.tm_min, tm.tm_sec
    );
}

fn logs_dir() -> PathBuf {
    let cache = match std::env::var_os("XDG_CACHE_HOME") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache"),
    };
    cache.join("assets-studio").join("launcher")
}

fn model_servers_dir() -> PathBuf {
    match std::env::var_os("LAUNCHER_MODEL_SERVERS") {
        Some(dir) => PathBuf::from(dir),
        None => PathBuf::from("model_servers"),
    }
}

/// What the studio's queue needs right now.
#[derive(Default, Debug, PartialEq)]
struct Demand {
    running: HashSet<String>,
    /// Servers with jobs ready to be sent, by their oldest such job.
    ready: Vec<String>,
}

impl Demand {
    fn wants(&self, server: &str) -> bool {
        self.running.contains(server) || self.ready.iter().any(|s| s == server)
    }
}

fn text<'a>(job: &'a Value, key: &str) -> Option<&'a str> {
    job.get(key)?.as_str()
}

/// The demand of the active (queued, waiting or running) jobs.
fn demand_of(jobs: &Value) -> Option<Demand> {
    let mut jobs: Vec<&Value> = jobs.as_array()?.iter().collect();
    let mut active = HashSet::new();
    let mut demand = Demand::default();
    for job in &jobs {
        active.insert(text(job, "id")?);
        text(job, "created_at")?;
        text(job, "server")?;
        if text(job, "status")? == "running" {
            demand.running.insert(text(job, "server")?.to_string());
        }
    }
    jobs.sort_by_key(|job| text(job, "created_at").unwrap_or_default());
    for job in jobs {
        let server = text(job, "server")?;
        if text(job, "status")? == "running" || demand.ready.iter().any(|s| s == server) {
            continue;
        }
        // A dependency that is no longer active has finished; if it failed,
        // the studio fails this job too.
        let waiting = job
            .get("dependencies")
            .and_then(Value::as_object)
            .is_some_and(|deps| {
                deps.values()
                    .any(|dep| text(dep, "job_id").is_some_and(|id| active.contains(id)))
            });
        if !waiting {
            demand.ready.push(server.to_string());
        }
    }
    Some(demand)
}

fn killpg(pid: i32, signal: i32) -> Result<(), i32> {
    if pid <= 0 {
        return Err(libc::ESRCH);
    }
    if unsafe { libc::killpg(pid, signal) } == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(0))
    }
}

fn sleep(seconds: f64) {
    std::thread::sleep(Duration::from_secs_f64(seconds));
}

/// Ctrl+C first (the servers unload the model and free the GPU cleanly),
/// then SIGTERM, then SIGKILL; `wait` returns true once the process ended.
fn stop_group(pid: i32, wait: &mut dyn FnMut(f64) -> bool) {
    for (signal, seconds) in [
        (libc::SIGINT, STOP_GRACE_S),
        (libc::SIGTERM, 10.0),
        (libc::SIGKILL, 5.0),
    ] {
        if killpg(pid, signal) == Err(libc::ESRCH) {
            return;
        }
        if wait(seconds) {
            return;
        }
    }
}

enum Process {
    /// `just <recipe>` in its own session, so that a stop reaches the whole
    /// chain (just -> nix develop -> uv -> the server).
    Child(Child),
    /// A server another launcher started (not our child: no exit code).
    Adopted(i32),
}

impl Process {
    fn spawn(recipe: &str) -> std::io::Result<Process> {
        let logs = logs_dir();
        fs::create_dir_all(&logs)?;
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(logs.join(format!("{recipe}.log")))?;
        writeln!(file, "\n=== {} just {recipe}", timestamp())?;
        let servers = model_servers_dir();
        let mut command = Command::new("just");
        // The launcher runs in the studio's environment; each server has its own.
        command
            .arg("--justfile")
            .arg(servers.join("justfile"))
            .arg(recipe)
            .current_dir(&servers)
            .env_remove("VIRTUAL_ENV")
            .stdin(Stdio::null())
            .stdout(file.try_clone()?)
            .stderr(file);
        unsafe {
            command.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
        Ok(Process::Child(command.spawn()?))
    }

    fn pid(&self) -> i32 {
        match self {
            Process::Child(child) => child.id() as i32,
            Process::Adopted(pid) => *pid,
        }
    }

    /// The exit code once it ended (0 for an adopted one: unknown).
    fn poll(&mut self) -> Option<i32> {
        match self {
            Process::Child(child) => match child.try_wait() {
                Ok(Some(status)) => Some(
                    status
                        .code()
                        .unwrap_or_else(|| -status.signal().unwrap_or(1)),
                ),
                Ok(None) => None,
                Err(_) => Some(1),
            },
            Process::Adopted(pid) => match killpg(*pid, 0) {
                Ok(()) => None,
                Err(_) => Some(0),
            },
        }
    }

    fn stop(&mut self) {
        let pid = self.pid();
        stop_group(pid, &mut |seconds| {
            let deadline = Instant::now() + Duration::from_secs_f64(seconds);
            while Instant::now() < deadline {
                if self.poll().is_some() {
                    return true;
                }
                sleep(0.1);
            }
            false
        });
    }
}

fn timestamp() -> String {
    let mut now: libc::time_t = 0;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    unsafe {
        libc::time(&mut now);
        libc::localtime_r(&now, &mut tm);
    }
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

struct Current {
    server: String,
    process: Process,
    idle_since: Option<f64>,
}

struct Launcher {
    config: Config,
    current: Option<Current>,
    failed_at: HashMap<String, f64>,
    /// The studio sees a stopped server go down only at its next check.
    stopped_at: HashMap<String, f64>,
    waiting_for: Option<String>,
    /// The last poll's view, for the decision on exit.
    demand: Demand,
    states: HashMap<String, String>,
}

fn recipe_of(server: &str) -> Option<&'static str> {
    RECIPES
        .iter()
        .find(|(id, _)| *id == server)
        .map(|(_, recipe)| *recipe)
}

impl Launcher {
    fn new(config: Config) -> Launcher {
        Launcher {
            config,
            current: None,
            failed_at: HashMap::new(),
            stopped_at: HashMap::new(),
            waiting_for: None,
            demand: Demand::default(),
            states: HashMap::new(),
        }
    }

    fn startable(&self, now: f64, demand: &Demand) -> Vec<String> {
        demand
            .ready
            .iter()
            .filter(|server| {
                recipe_of(server).is_some()
                    && self
                        .failed_at
                        .get(*server)
                        .is_none_or(|at| now - at >= self.config.backoff_s)
            })
            .cloned()
            .collect()
    }

    /// One poll: `states` maps studio server ids to their state.
    fn step(&mut self, now: f64, demand: Demand, states: HashMap<String, String>) {
        let mut exited = None;
        if let Some(current) = self.current.as_mut() {
            if let Some(code) = current.process.poll() {
                exited = Some((current.server.clone(), code));
            }
        }
        if let Some((server, code)) = exited {
            if code == EXIT_GPU_BROKEN {
                log(&format!("{server} broke its GPU state; restarting it"));
            } else {
                log(&format!(
                    "{server} exited with code {code}; not restarted for {:.0} s",
                    self.config.backoff_s
                ));
                self.failed_at.insert(server, now);
            }
            self.current = None;
        }
        if self.current.is_some() {
            self.demand = demand;
            self.states = states;
            self.step_current(now);
            return;
        }
        let wanted = self.startable(now, &demand).into_iter().next();
        self.demand = demand;
        self.states = states;
        let Some(wanted) = wanted else { return };
        // A managed server someone else started holds the GPU: wait for it.
        let busy = RECIPES.iter().map(|(id, _)| *id).find(|server| {
            self.states
                .get(*server)
                .map_or("unavailable", String::as_str)
                != "unavailable"
                && self
                    .stopped_at
                    .get(*server)
                    .is_none_or(|at| now - at >= STALE_S)
        });
        if let Some(busy) = busy {
            if self.waiting_for.as_deref() != Some(&wanted) {
                log(&format!(
                    "{wanted} has jobs, but {busy} is already running (not started here)"
                ));
                self.waiting_for = Some(wanted);
            }
            return;
        }
        self.waiting_for = None;
        let recipe = recipe_of(&wanted).unwrap_or_default();
        log(&format!("starting {wanted} (just {recipe})"));
        match Process::spawn(recipe) {
            Ok(process) => {
                self.current = Some(Current {
                    server: wanted,
                    process,
                    idle_since: None,
                })
            }
            Err(error) => {
                log(&format!("could not start {wanted}: {error}"));
                self.failed_at.insert(wanted, now);
            }
        }
    }

    fn step_current(&mut self, now: f64) {
        let Some(server) = self.current.as_ref().map(|c| c.server.clone()) else {
            return;
        };
        if self.demand.wants(&server) {
            if let Some(current) = self.current.as_mut() {
                current.idle_since = None;
            }
            return;
        }
        let others = self
            .startable(now, &self.demand)
            .iter()
            .any(|s| *s != server);
        let limit = if others {
            self.config.switch_s
        } else {
            self.config.idle_s
        };
        let Some(current) = self.current.as_mut() else {
            return;
        };
        let idle_since = *current.idle_since.get_or_insert(now);
        if now - idle_since >= limit {
            log(&format!("stopping {server}: no jobs left"));
            current.process.stop();
            self.stopped_at.insert(server, now);
            self.current = None;
        }
    }

    /// Stop the server, unless it is busy or loading: then leave it running
    /// and leave its pid for the next launcher, which takes it over (a
    /// restart of the launcher must not lose a generation in progress).
    fn shutdown(&mut self) {
        let Some(mut current) = self.current.take() else {
            return;
        };
        let state = self.states.get(&current.server).map(String::as_str);
        let busy = self.demand.running.contains(&current.server)
            || matches!(state, Some("busy" | "loading"));
        if busy {
            let logs = logs_dir();
            let written = fs::create_dir_all(&logs).and_then(|()| {
                fs::write(
                    logs.join(format!("{}.pid", current.server)),
                    current.process.pid().to_string(),
                )
            });
            if let Err(error) = written {
                log(&format!(
                    "could not write the pid of {}: {error}",
                    current.server
                ));
            }
            log(&format!(
                "leaving {} running (busy); the next launcher takes it over",
                current.server
            ));
        } else {
            log(&format!("stopping {}", current.server));
            current.process.stop();
        }
    }

    /// Take over a server a previous launcher left running.
    fn adopt(&mut self) {
        let Ok(entries) = fs::read_dir(logs_dir()) else {
            return;
        };
        let mut paths: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "pid"))
            .collect();
        paths.sort();
        for path in paths {
            let server = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_string();
            let pid = fs::read_to_string(&path)
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0);
            let _ = fs::remove_file(&path);
            let mut process = Process::Adopted(pid);
            if self.current.is_none() && recipe_of(&server).is_some() && process.poll().is_none() {
                log(&format!(
                    "taking over {server} (pid {pid}) from the previous launcher"
                ));
                self.current = Some(Current {
                    server,
                    process,
                    idle_since: None,
                });
            }
        }
    }
}

fn fetch(studio: &str, path: &str) -> Result<Value, String> {
    let body = ureq::get(&format!("{studio}{path}"))
        .timeout(Duration::from_secs(10))
        .call()
        .map_err(|e| e.to_string())?
        .into_string()
        .map_err(|e| e.to_string())?;
    serde_json::from_str(&body).map_err(|e| e.to_string())
}

fn poll_studio(studio: &str, query: &str) -> Result<(Demand, HashMap<String, String>), String> {
    let jobs = fetch(studio, &format!("/api/jobs?{query}&limit=1000"))?;
    let servers = fetch(studio, "/api/servers")?;
    let demand = demand_of(&jobs).ok_or("unexpected jobs response")?;
    let states = servers
        .as_array()
        .ok_or("unexpected servers response")?
        .iter()
        .filter_map(|s| Some((text(s, "id")?.to_string(), text(s, "state")?.to_string())))
        .collect();
    Ok((demand, states))
}

extern "C" fn on_signal(_: libc::c_int) {
    TERMINATE.store(true, Ordering::SeqCst);
}

fn main() {
    let mut studio = "http://127.0.0.1:9000".to_string();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--studio" => studio = args.next().unwrap_or_else(|| usage()),
            _ => match arg.strip_prefix("--studio=") {
                Some(url) => studio = url.to_string(),
                None => usage(),
            },
        }
    }
    let studio = studio.trim_end_matches('/').to_string();
    let config = Config {
        poll_s: env_f64("LAUNCHER_POLL_S", 3.0),
        idle_s: env_f64("LAUNCHER_IDLE_S", 120.0),
        switch_s: env_f64("LAUNCHER_SWITCH_S", 10.0),
        backoff_s: env_f64("LAUNCHER_BACKOFF_S", 300.0),
    };
    let poll = Duration::from_secs_f64(config.poll_s);
    let mut launcher = Launcher::new(config);
    launcher.adopt();
    for signal in [libc::SIGTERM, libc::SIGINT] {
        unsafe {
            libc::signal(
                signal,
                on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t,
            )
        };
    }
    let query = ACTIVE
        .iter()
        .map(|s| format!("status={s}"))
        .collect::<Vec<_>>()
        .join("&");
    let start = Instant::now();
    let mut reachable = true;
    while !TERMINATE.load(Ordering::SeqCst) {
        match poll_studio(&studio, &query) {
            Ok((demand, states)) => {
                reachable = true;
                launcher.step(start.elapsed().as_secs_f64(), demand, states);
            }
            Err(error) => {
                if reachable {
                    log(&format!(
                        "studio unreachable ({error}); keeping the current server"
                    ));
                }
                reachable = false;
            }
        }
        let wake = Instant::now() + poll;
        while Instant::now() < wake && !TERMINATE.load(Ordering::SeqCst) {
            sleep(0.05);
        }
    }
    launcher.shutdown();
}

fn usage() -> ! {
    eprintln!("usage: assets-launcher [--studio URL]");
    std::process::exit(2);
}
