import type { Asset } from "../api/client";
import { assetName, bytes, kindLabel } from "../format";
import { AssetThumb } from "./AssetThumb";

export function AssetCard({
  asset,
  selected = false,
  onClick,
  onDoubleClick,
}: {
  asset: Asset;
  selected?: boolean;
  onClick: () => void;
  onDoubleClick?: (() => void) | undefined;
}) {
  return (
    <button
      class={`card${selected ? " selected" : ""}`}
      aria-pressed={selected}
      onClick={onClick}
      onDblClick={onDoubleClick}
    >
      <span class="thumb">
        <AssetThumb asset={asset} />
      </span>
      <span class="name" title={assetName(asset)}>
        {asset.favorite ? "★ " : ""}
        {assetName(asset)}
      </span>
      <span class="sub">
        {kindLabel(asset.kind)} · {bytes(asset.size_bytes)}
      </span>
    </button>
  );
}
