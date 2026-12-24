import React, { useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts";
import { Download, Eye, EyeOff, Network, Sliders, ZoomIn, ZoomOut, RotateCcw } from "lucide-react";
import { fetchDatasetSamples, fetchLandmarksInspection, fetchGraphAttention } from "../../services/api";

const ANAT_DISPLAY: Record<string, string> = {
  // Legacy 13
  radius_distal: "Radius",
  ulna_distal: "Ulna",
  carpal_scaphoid_lunate: "2. Scaphoid-Lunate Region",
  carpal_capitate: "3. Capitate",
  carpal_hamate: "4. Hamate",
  carpal_triquetrum: "5. Triquetrum",
  mc1_epiphysis: "6. First Metacarpal Epiphysis",
  mc2_epiphysis: "7. Second Metacarpal Epiphysis",
  mc3_epiphysis: "8. Third Metacarpal Epiphysis",
  mc4_epiphysis: "9. Fourth Metacarpal Epiphysis",
  mc5_epiphysis: "10. Fifth Metacarpal Epiphysis",
  phalanx_thumb_prox: "11. Thumb Proximal Phalanx",
  phalanx_mid_prox: "12. Middle Finger Proximal Phalanx",
  // TW-RUS 13 (Point numbering 1..13)
  mc1: "3. First metacarpal distal epiphysis",
  mc3: "4. Third metacarpal distal epiphysis",
  mc5: "5. Fifth metacarpal distal epiphysis",
  prox_phalanx_1: "6. First proximal phalanx epiphysis",
  prox_phalanx_3: "7. Third proximal phalanx reference point",
  prox_phalanx_5: "8. Fifth proximal phalanx reference point",
  mid_phalanx_3: "9. Third middle phalanx reference point",
  mid_phalanx_5: "10. Fifth middle phalanx reference point",
  dist_phalanx_1: "11. First distal phalanx reference point",
  dist_phalanx_3: "12. Third distal phalanx reference point",
  dist_phalanx_5: "13. Fifth distal phalanx reference point",
};

function nodeDisplayNum(n: any, fallbackIdx: number, base?: number): number {
  if (n?.display_index !== undefined && n?.display_index !== null) return Number(n.display_index);
  return (base ?? 0) + fallbackIdx;
}

function shortRegionTag(n: any, idxNum: number): string {
  if (n?.display_name) return `${idxNum}. ${n.display_name}`;
  return String(n?.name || "").replace("carpal_", "c_").replace("_epiphysis", "").replace("_phalanx_", " P");
}

const LANDMARK_COLORS = [
  "#ef4444", "#f97316",
  "#f59e0b", "#eab308", "#84cc16", "#22c55e",
  "#10b981", "#14b8a6", "#06b6d4", "#0ea5e9", "#3b82f6",
  "#8b5cf6", "#ec4899",
];

type LandmarkViewMode = "orig" | "individual" | "combined" | "gt_vs_pred" | "pseudo_vs_pred" | "charts";

interface Props {
  mode: "landmarks" | "graph";
  activeRunId: string;
  initialSampleId?: string;
}

export const InterpretabilityPanels: React.FC<Props> = ({ mode, activeRunId, initialSampleId }) => {
  const [sampleId, setSampleId] = useState(initialSampleId || "");
  const [sexOverride, setSexOverride] = useState<string>("");
  const [normalizeOrient, setNormalizeOrient] = useState<boolean>(false);
  const [viewMode, setViewMode] = useState<LandmarkViewMode>("combined");
  const [selectedLmIdx, setSelectedLmIdx] = useState<number>(0);
  const [opacity, setOpacity] = useState(0.55);
  const [zoom, setZoom] = useState(1.0);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [showPseudo, setShowPseudo] = useState(true);
  const [visibleNodes, setVisibleNodes] = useState<Record<number, boolean>>(() => {
    const m: Record<number, boolean> = {};
    for (let i = 0; i < 13; i++) m[i] = true;
    return m;
  });

  // Graph controls
  const [layerIdx, setLayerIdx] = useState<number>(1);
  const [headIdx, setHeadIdx] = useState<number>(-1); // -1 = mean across 4 heads
  const [selectedNode, setSelectedNode] = useState<number | null>(8);
  const [filmView, setFilmView] = useState<"norms" | "params">("norms");
  const graphSvgRef = useRef<SVGSVGElement | null>(null);

  const { data: testSamples } = useQuery({
    queryKey: ["interpretabilitySamples"],
    queryFn: () => fetchDatasetSamples({ split: "test", page: 1, limit: 20 }),
  });

  const activeId = sampleId || initialSampleId || testSamples?.samples?.[0]?.id || "";

  const { data: lmData, isLoading: loadingLm, error: lmError } = useQuery({
    queryKey: ["landmarksInspect", activeId, activeRunId, sexOverride, normalizeOrient],
    queryFn: () => fetchLandmarksInspection(activeId, activeRunId, sexOverride || undefined, normalizeOrient),
    enabled: mode === "landmarks" && !!activeId,
  });

  const { data: gatData, isLoading: loadingGat, error: gatError } = useQuery({
    queryKey: ["graphInspect", activeId, activeRunId, sexOverride],
    queryFn: () => fetchGraphAttention(activeId, activeRunId, sexOverride || undefined),
    enabled: mode === "graph" && !!activeId,
  });

  const toggleAllNodes = (val: boolean) => {
    const next: Record<number, boolean> = {};
    for (let i = 0; i < 13; i++) next[i] = val;
    setVisibleNodes(next);
  };

  // Compute active 13x13 attention matrix from GAT forward pass
  const attnMatrix: number[][] = useMemo(() => {
    const raw = gatData?.gat_attention;
    if (!raw || raw.length === 0) return [];
    const layer = raw[Math.min(layerIdx, raw.length - 1)]; // [4, 13, 13]
    if (!layer || layer.length === 0) return [];
    if (headIdx >= 0 && headIdx < layer.length) return layer[headIdx];
    const n = layer[0].length;
    const avg = Array.from({ length: n }, () => Array(n).fill(0));
    for (let h = 0; h < layer.length; h++) {
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < n; j++) {
          avg[i][j] += layer[h][i][j] / layer.length;
        }
      }
    }
    return avg;
  }, [gatData, layerIdx, headIdx]);

  const filmNormData = useMemo(() => {
    if (!gatData?.film?.pre_film_norm || !gatData?.film?.post_film_norm) return [];
    const sc = gatData.film.sex_comparison;
    const gm = gatData.film.gamma_node_mean || [];
    const bm = gatData.film.beta_node_mean || [];
    const base = gatData.display_index_base ?? 0;
    return (gatData.nodes || []).map((n: any, idx: number) => ({
      name: shortRegionTag(n, nodeDisplayNum(n, idx, base)),
      pre: gatData.film.pre_film_norm[idx],
      post: gatData.film.post_film_norm[idx],
      maleNorm: sc?.male_post_film_norm?.[idx] ?? null,
      femaleNorm: sc?.female_post_film_norm?.[idx] ?? null,
      gammaMean: gm[idx] ?? 0,
      betaMean: bm[idx] ?? 0,
    }));
  }, [gatData]);

  const handleExportGraphPng = () => {
    if (!gatData?.clahe_b64 || !graphSvgRef.current) return;
    const canvas = document.createElement("canvas");
    canvas.width = 768;
    canvas.height = 768;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const bg = new Image();
    bg.onload = () => {
      ctx.drawImage(bg, 0, 0, 768, 768);
      const xml = new XMLSerializer().serializeToString(graphSvgRef.current!);
      const svgBlob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
      const url = URL.createObjectURL(svgBlob);
      const ov = new Image();
      ov.onload = () => {
        ctx.drawImage(ov, 0, 0, 768, 768);
        URL.revokeObjectURL(url);
        const link = document.createElement("a");
        link.download = `osga_graph_${activeId}_L${layerIdx + 1}_${headIdx < 0 ? "mean" : `H${headIdx + 1}`}.png`;
        link.href = canvas.toDataURL("image/png");
        link.click();
      };
      ov.src = url;
    };
    bg.src = gatData.clahe_b64;
  };

  return (
    <div className="space-y-6">
      {/* Header & Sample Selector */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div>
          <div className="text-xs font-bold text-[#7e8a9f] uppercase tracking-wider">
            OSGA-Net / {mode === "landmarks" ? "Anatomical Localization" : "Structural Graph Reasoning"}
          </div>
          <h1 className="text-2xl font-extrabold text-[#1a253c] dark:text-slate-100 mt-1">
            {mode === "landmarks" ? "13 Ossification Landmark Heatmaps" : "Anatomical Graph Attention & FiLM"}
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <select value={activeId} onChange={(e) => setSampleId(e.target.value)} className="px-3 py-2 rounded-xl border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-900 font-medium">
            {(testSamples?.samples || []).map((s: any) => (
              <option key={s.id} value={s.id}>Test RSNA #{s.id} ({s.sex}, {s.boneage_months}m)</option>
            ))}
          </select>
          <select value={sexOverride} onChange={(e) => setSexOverride(e.target.value)} className="px-3 py-2 rounded-xl border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-900 font-medium">
            <option value="">Dataset Sex (Default)</option>
            <option value="male">Counterfactual: Male</option>
            <option value="female">Counterfactual: Female</option>
          </select>
          {mode === "graph" && (
            <button type="button" onClick={handleExportGraphPng} className="px-3.5 py-2 rounded-xl bg-[#6378ec] hover:bg-[#5267dc] text-white font-bold flex items-center gap-1.5">
              <Download className="w-3.5 h-3.5" /> Export PNG
            </button>
          )}
        </div>
      </div>

      {(lmError || gatError) && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs">
          {String((lmError || gatError) as Error)}
        </div>
      )}

      {/* LANDMARK VISUALIZATION VIEW */}
      {mode === "landmarks" && (
        <>
          {/* Mode & View Controls */}
          <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800 space-y-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap gap-1.5">
                {[
                  { id: "orig", label: "A. Original X-ray (13 Colors)" },
                  { id: "individual", label: "B. Individual Heatmap" },
                  { id: "combined", label: "C. Combined Heatmap" },
                  { id: "gt_vs_pred", label: "D. Ground Truth vs Pred" },
                  { id: "pseudo_vs_pred", label: "E. Pseudo vs Pred" },
                  { id: "charts", label: "F. Dispersion & Error" },
                ].map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => setViewMode(m.id as LandmarkViewMode)}
                    className={`px-3 py-1.5 rounded-lg font-bold transition ${viewMode === m.id ? "bg-[#6378ec] text-white" : "bg-[#f7f9fd] dark:bg-slate-800 text-[#55637e] dark:text-slate-300"}`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
              <label className="flex items-center gap-1.5 cursor-pointer font-semibold text-[#55637e] dark:text-slate-300">
                <input type="checkbox" checked={normalizeOrient} onChange={(e) => setNormalizeOrient(e.target.checked)} />
                Auto-Align Orientation
              </label>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-4 pt-2 border-t border-[#f0f2f8] dark:border-slate-800">
              <div className="flex items-center gap-3">
                <span className="font-bold text-[#55637e] dark:text-slate-300 flex items-center gap-1"><Sliders className="w-3.5 h-3.5" /> Heatmap Opacity</span>
                <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} className="w-28" />
                <span className="font-mono">{Math.round(opacity * 100)}%</span>
              </div>
              <div className="flex items-center gap-2">
                <button type="button" onClick={() => setZoom((z) => Math.max(1, Number((z - 0.25).toFixed(2))))} className="p-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700"><ZoomOut className="w-4 h-4" /></button>
                <span className="font-mono font-bold">{zoom.toFixed(2)}×</span>
                <button type="button" onClick={() => setZoom((z) => Math.min(3, Number((z + 0.25).toFixed(2))))} className="p-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700"><ZoomIn className="w-4 h-4" /></button>
                <button type="button" onClick={() => setPan((p) => ({ ...p, x: p.x - 20 }))} className="px-2 py-1 rounded-lg border border-[#e2e8f0] dark:border-slate-700">←</button>
                <button type="button" onClick={() => setPan((p) => ({ ...p, x: p.x + 20 }))} className="px-2 py-1 rounded-lg border border-[#e2e8f0] dark:border-slate-700">→</button>
                <button type="button" onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); }} className="p-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700"><RotateCcw className="w-4 h-4" /></button>
                <label className="flex items-center gap-1.5 ml-2 cursor-pointer font-semibold">
                  <input type="checkbox" checked={showPseudo} onChange={(e) => setShowPseudo(e.target.checked)} />
                  Show Otsu Pseudo-Landmarks (×)
                </label>
              </div>
            </div>
          </div>

          {loadingLm || !lmData ? (
            <div className="p-12 text-center text-xs text-[#8c98ad]">Extracting 13 landmark heatmaps & quality metrics from {activeRunId}...</div>
          ) : (() => {
            const nodes = lmData.nodes || [];
            const channels = lmData.heatmap_channels || [];
            const dispBase = lmData.display_index_base ?? 0;
            const origW = lmData.orig_size?.[0] || lmData.img_size || 384;
            const origH = lmData.orig_size?.[1] || lmData.img_size || 384;
            const selNode = nodes[selectedLmIdx] || nodes[0];
            const selChannel = channels[selectedLmIdx] || channels[0];
            const chartData = nodes.map((n: any) => ({
              name: `${nodeDisplayNum(n, n.node_id, dispBase)}`,
              label: n.display_name || n.name,
              spreadPct: n.spatial_std_norm != null ? Number((n.spatial_std_norm * 100).toFixed(2)) : 0,
              rawPeak: n.raw_peak_activation != null ? Number(n.raw_peak_activation.toFixed(3)) : 0,
              errPx: n.localization_error_px != null ? Number(n.localization_error_px.toFixed(2)) : 0,
            }));

            return (
              <div className="space-y-6">
                {/* Main Viewer + 13 Landmark Legend */}
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  <div className="lg:col-span-8 bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
                    {/* MODE A: Original X-ray & Preprocessed 384x384 Side-by-Side Alignment */}
                    {viewMode === "orig" && (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        <div>
                          <div className="text-xs font-bold mb-2 text-[#55637e] dark:text-slate-300">Original Hand X-ray ({origW}×{origH}px) — 13 Colored Landmarks</div>
                          <div className="bg-black rounded-xl overflow-hidden flex items-center justify-center p-1 aspect-square">
                            <div className="relative max-w-full max-h-full" style={{ aspectRatio: `${origW} / ${origH}`, height: origH >= origW ? "100%" : "auto", width: origW > origH ? "100%" : "auto", transform: `scale(${zoom}) translate(${pan.x}px, ${pan.y}px)` }}>
                              <img src={lmData.orig_b64 || lmData.clahe_b64} alt="Original Radiograph" className="w-full h-full object-fill block" />
                              <svg viewBox={`0 0 ${origW} ${origH}`} className="absolute inset-0 w-full h-full">
                                {nodes.map((n: any) => visibleNodes[n.node_id] && (
                                  <g key={n.node_id} onClick={() => setSelectedLmIdx(n.node_id)} className="cursor-pointer">
                                    {showPseudo && n.pseudo_x_orig_px != null && n.pseudo_y_orig_px != null && (
                                      <g transform={`translate(${n.pseudo_x_orig_px}, ${n.pseudo_y_orig_px})`}>
                                        <line x1={-Math.max(origW, origH) * 0.011} y1={-Math.max(origW, origH) * 0.011} x2={Math.max(origW, origH) * 0.011} y2={Math.max(origW, origH) * 0.011} stroke="#22d3ee" strokeWidth={Math.max(origW, origH) * 0.004} />
                                        <line x1={Math.max(origW, origH) * 0.011} y1={-Math.max(origW, origH) * 0.011} x2={-Math.max(origW, origH) * 0.011} y2={Math.max(origW, origH) * 0.011} stroke="#22d3ee" strokeWidth={Math.max(origW, origH) * 0.004} />
                                      </g>
                                    )}
                                    {n.x_orig_px != null && (
                                      <>
                                        <circle
                                          cx={n.x_orig_px}
                                          cy={n.y_orig_px}
                                          r={Math.max(origW, origH) * (selectedLmIdx === n.node_id ? 0.017 : 0.012)}
                                          fill={n.color || LANDMARK_COLORS[n.node_id]}
                                          fillOpacity={0.85}
                                          stroke="#ffffff"
                                          strokeWidth={Math.max(origW, origH) * 0.003}
                                        />
                                        <text x={n.x_orig_px + Math.max(origW, origH) * 0.016} y={n.y_orig_px + Math.max(origW, origH) * 0.008} fill="#fef08a" fontSize={Math.max(origW, origH) * 0.025} fontWeight="bold">
                                          {nodeDisplayNum(n, n.node_id, dispBase)}
                                        </text>
                                      </>
                                    )}
                                  </g>
                                ))}
                              </svg>
                            </div>
                          </div>
                        </div>
                        <div>
                          <div className="text-xs font-bold mb-2 text-[#55637e] dark:text-slate-300">Preprocessed Model Input ({lmData.img_size}×{lmData.img_size} CLAHE)</div>
                          <div className="bg-black rounded-xl overflow-hidden aspect-square relative">
                            <img src={lmData.clahe_b64} alt="Preprocessed" style={{ transform: `scale(${zoom}) translate(${pan.x}px, ${pan.y}px)` }} className="w-full h-full object-contain" />
                            <svg viewBox="0 0 100 100" style={{ transform: `scale(${zoom}) translate(${pan.x}px, ${pan.y}px)` }} className="absolute inset-0 w-full h-full">
                              {nodes.map((n: any) => visibleNodes[n.node_id] && (
                                <g key={n.node_id} onClick={() => setSelectedLmIdx(n.node_id)} className="cursor-pointer">
                                  {showPseudo && n.pseudo_x_norm != null && (
                                    <g transform={`translate(${n.pseudo_x_norm * 100}, ${n.pseudo_y_norm * 100})`}>
                                      <line x1="-1.5" y1="-1.5" x2="1.5" y2="1.5" stroke="#22d3ee" strokeWidth="0.6" />
                                      <line x1="1.5" y1="-1.5" x2="-1.5" y2="1.5" stroke="#22d3ee" strokeWidth="0.6" />
                                    </g>
                                  )}
                                  {n.x_norm != null && (
                                    <>
                                      <circle cx={n.x_norm * 100} cy={n.y_norm * 100} r={selectedLmIdx === n.node_id ? 2.4 : 1.7} fill={n.color || LANDMARK_COLORS[n.node_id]} stroke="#fff" strokeWidth={0.5} />
                                      <text x={n.x_norm * 100 + 2.2} y={n.y_norm * 100 + 1} fill="#fef08a" fontSize="3.1" fontWeight="bold">{nodeDisplayNum(n, n.node_id, dispBase)}</text>
                                    </>
                                  )}
                                </g>
                              ))}
                            </svg>
                          </div>
                        </div>
                      </div>
                    )}

                    {/* MODE B: Individual Clicked Landmark Heatmap & Definition */}
                    {viewMode === "individual" && selNode && (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-5 items-center">
                        <div>
                          <div className="text-xs font-bold mb-2 flex items-center gap-2">
                            <span className="w-3 h-3 rounded-full inline-block" style={{ backgroundColor: selNode.color || LANDMARK_COLORS[selNode.node_id] }} />
                            <span>#{nodeDisplayNum(selNode, selNode.node_id, dispBase)}: {selNode.display_name || selNode.name} — Isolated Channel Activation</span>
                          </div>
                          <div className="bg-black rounded-xl overflow-hidden aspect-square relative">
                            {selChannel?.overlay_b64 && <img src={selChannel.overlay_b64} alt={selNode.name} className="w-full h-full object-contain" />}
                            <svg viewBox="0 0 100 100" className="absolute inset-0 w-full h-full pointer-events-none">
                              {selNode.x_norm != null && (
                                <>
                                  <circle cx={selNode.x_norm * 100} cy={selNode.y_norm * 100} r={3.2} fill="none" stroke="#ffffff" strokeWidth={0.9} />
                                  <circle cx={selNode.x_norm * 100} cy={selNode.y_norm * 100} r={1.6} fill={selNode.color || LANDMARK_COLORS[selNode.node_id]} />
                                </>
                              )}
                              {showPseudo && selNode.pseudo_x_norm != null && (
                                <g transform={`translate(${selNode.pseudo_x_norm * 100}, ${selNode.pseudo_y_norm * 100})`}>
                                  <line x1="-2" y1="-2" x2="2" y2="2" stroke="#22d3ee" strokeWidth="0.7" />
                                  <line x1="2" y1="-2" x2="-2" y2="2" stroke="#22d3ee" strokeWidth="0.7" />
                                </g>
                              )}
                            </svg>
                          </div>
                        </div>
                        <div className="space-y-3 text-xs">
                          <div className="p-3 rounded-xl bg-[#f7f9fd] dark:bg-slate-800 space-y-1">
                            <div className="text-[10px] font-bold uppercase text-[#8c98ad]">Anatomical Definition</div>
                            <div className="font-bold text-sm">{selNode.display_name} (<code className="font-mono">{selNode.name}</code>)</div>
                            <p className="text-[#55637e] dark:text-slate-300 leading-relaxed">{selNode.anatomical_definition}</p>
                          </div>
                          <div className="grid grid-cols-2 gap-2 font-mono">
                            <div className="p-2.5 rounded-xl bg-[#f7f9fd] dark:bg-slate-800"><div className="text-[10px] font-sans text-[#8c98ad]">Normalized [0,1]</div><div className="font-bold">({selNode.x_norm?.toFixed(4)}, {selNode.y_norm?.toFixed(4)})</div></div>
                            <div className="p-2.5 rounded-xl bg-[#f7f9fd] dark:bg-slate-800"><div className="text-[10px] font-sans text-[#8c98ad]">Original Pixels</div><div className="font-bold">({selNode.x_orig_px}px, {selNode.y_orig_px}px)</div></div>
                            <div className="p-2.5 rounded-xl bg-[#f7f9fd] dark:bg-slate-800"><div className="text-[10px] font-sans text-[#8c98ad]">Spatial Spread (σ_xy)</div><div className="font-bold">{selNode.spatial_std_norm ?? "—"}</div></div>
                            <div className="p-2.5 rounded-xl bg-[#f7f9fd] dark:bg-slate-800"><div className="text-[10px] font-sans text-[#8c98ad]">Raw Peak (Uncalibrated)</div><div className="font-bold">{selNode.raw_peak_activation ?? "—"}</div></div>
                            <div className="p-2.5 rounded-xl bg-[#f7f9fd] dark:bg-slate-800"><div className="text-[10px] font-sans text-[#8c98ad]">Spatial Entropy</div><div className="font-bold">{selNode.entropy_norm ?? "—"}</div></div>
                            <div className="p-2.5 rounded-xl bg-[#f7f9fd] dark:bg-slate-800"><div className="text-[10px] font-sans text-[#8c98ad]">GAT Readout Weight</div><div className="font-bold">{selNode.readout_weight?.toFixed(4)}</div></div>
                          </div>
                        </div>
                      </div>
                    )}

                    {/* MODE C: Combined Heatmap Overlay */}
                    {viewMode === "combined" && (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        <div>
                          <div className="text-xs font-bold mb-2 text-[#55637e] dark:text-slate-300">Preprocessed CLAHE ({lmData.img_size}×{lmData.img_size})</div>
                          <div className="bg-black rounded-xl overflow-hidden aspect-square flex items-center justify-center relative">
                            <img src={lmData.clahe_b64} alt="Original CLAHE" style={{ transform: `scale(${zoom}) translate(${pan.x}px, ${pan.y}px)` }} className="w-full h-full object-contain transition-transform" />
                          </div>
                        </div>
                        <div>
                          <div className="text-xs font-bold mb-2 text-[#55637e] dark:text-slate-300">Combined Heatmap & 13-Color Predictions</div>
                          <div className="bg-black rounded-xl overflow-hidden aspect-square relative">
                            <img src={lmData.clahe_b64} alt="X-ray" style={{ transform: `scale(${zoom}) translate(${pan.x}px, ${pan.y}px)` }} className="absolute inset-0 w-full h-full object-contain transition-transform" />
                            {lmData.composite_heatmap_b64 && (
                              <img src={lmData.composite_heatmap_b64} alt="Heatmap" style={{ opacity, transform: `scale(${zoom}) translate(${pan.x}px, ${pan.y}px)` }} className="absolute inset-0 w-full h-full object-contain transition-transform" />
                            )}
                            <svg viewBox="0 0 100 100" style={{ transform: `scale(${zoom}) translate(${pan.x}px, ${pan.y}px)` }} className="absolute inset-0 w-full h-full transition-transform">
                              {nodes.map((n: any) => visibleNodes[n.node_id] && (
                                <g key={n.node_id} onClick={() => setSelectedLmIdx(n.node_id)} className="cursor-pointer">
                                  {showPseudo && (
                                    <g transform={`translate(${n.pseudo_x_norm * 100}, ${n.pseudo_y_norm * 100})`}>
                                      <line x1="-1.5" y1="-1.5" x2="1.5" y2="1.5" stroke="#22d3ee" strokeWidth="0.6" />
                                      <line x1="1.5" y1="-1.5" x2="-1.5" y2="1.5" stroke="#22d3ee" strokeWidth="0.6" />
                                    </g>
                                  )}
                                  {n.x_norm !== null && (
                                    <>
                                      <circle cx={n.x_norm * 100} cy={n.y_norm * 100} r={selectedLmIdx === n.node_id ? 2.4 : 1.8} fill={n.color || LANDMARK_COLORS[n.node_id]} fillOpacity={0.9} stroke="#fff" strokeWidth="0.55" />
                                      <text x={n.x_norm * 100 + 2} y={n.y_norm * 100 + 1} fill="#fef08a" fontSize="3.2" fontWeight="bold">{nodeDisplayNum(n, n.node_id, dispBase)}</text>
                                    </>
                                  )}
                                </g>
                              ))}
                            </svg>
                          </div>
                        </div>
                      </div>
                    )}

                    {/* MODE D: Expert Ground Truth vs Prediction (ONLY when CSV GT exists) */}
                    {viewMode === "gt_vs_pred" && (
                      lmData.ground_truth_available ? (
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 items-start">
                          <div className="bg-black rounded-xl overflow-hidden aspect-square relative">
                            <img src={lmData.clahe_b64} alt="GT vs Pred" className="w-full h-full object-contain" />
                            <svg viewBox="0 0 100 100" className="absolute inset-0 w-full h-full">
                              {nodes.map((n: any) => visibleNodes[n.node_id] && n.gt_x_norm != null && n.x_norm != null && (
                                <g key={n.node_id}>
                                  <line x1={n.gt_x_norm * 100} y1={n.gt_y_norm * 100} x2={n.x_norm * 100} y2={n.y_norm * 100} stroke="#facc15" strokeWidth="0.55" strokeDasharray="1.2,1.2" />
                                  <rect x={n.gt_x_norm * 100 - 1.3} y={n.gt_y_norm * 100 - 1.3} width="2.6" height="2.6" fill="#10b981" stroke="#fff" strokeWidth="0.4" />
                                  <circle cx={n.x_norm * 100} cy={n.y_norm * 100} r={1.6} fill={n.color || LANDMARK_COLORS[n.node_id]} stroke="#fff" strokeWidth="0.45" />
                                </g>
                              ))}
                            </svg>
                          </div>
                          <div className="max-h-96 overflow-y-auto text-xs font-mono">
                            <table className="w-full text-left">
                              <thead className="text-[10px] uppercase text-[#8c98ad] border-b"><tr><th className="py-1.5">Joint</th><th>GT px</th><th>Pred px</th><th>Err (px)</th></tr></thead>
                              <tbody className="divide-y">
                                {nodes.map((n: any) => (
                                  <tr key={n.node_id}><td className="py-1 font-sans">{nodeDisplayNum(n, n.node_id, dispBase)}: {n.display_name}</td><td>{n.gt_x_orig_px ?? "—"}, {n.gt_y_orig_px ?? "—"}</td><td>{n.x_orig_px}, {n.y_orig_px}</td><td className="font-bold">{n.localization_error_px ?? "—"}</td></tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        </div>
                      ) : (
                        <div className="p-8 rounded-xl bg-amber-50 dark:bg-amber-950/30 border border-amber-200 dark:border-amber-800 text-xs text-amber-900 dark:text-amber-200 space-y-2">
                          <div className="font-bold text-sm">Expert Ground-Truth Annotations Unavailable for Case #{activeId}</div>
                          <p>Official RSNA Pediatric Bone Age radiographs do not include radiologist landmark coordinates. OSGA-Net never substitutes Otsu template pseudo-labels as anatomical ground truth.</p>
                          <p>To enable Ground Truth vs. Prediction metrics, populate <code className="font-mono">data/landmark_annotations.csv</code> using <code className="font-mono">data/landmark_annotations_template.csv</code>. You can inspect weak pseudo-label shifts right now under <strong>E. Pseudo vs Pred</strong>.</p>
                        </div>
                      )
                    )}

                    {/* MODE E: Template Pseudo-Landmark vs Model Prediction */}
                    {viewMode === "pseudo_vs_pred" && (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 items-start">
                        <div className="bg-black rounded-xl overflow-hidden aspect-square relative">
                          <img src={lmData.clahe_b64} alt="Pseudo vs Pred" className="w-full h-full object-contain" />
                          <svg viewBox="0 0 100 100" className="absolute inset-0 w-full h-full">
                            {nodes.map((n: any) => visibleNodes[n.node_id] && n.x_norm != null && (
                              <g key={n.node_id} onClick={() => setSelectedLmIdx(n.node_id)} className="cursor-pointer">
                                <line x1={n.pseudo_x_norm * 100} y1={n.pseudo_y_norm * 100} x2={n.x_norm * 100} y2={n.y_norm * 100} stroke="#38bdf8" strokeWidth="0.55" strokeDasharray="1.5,1" />
                                <g transform={`translate(${n.pseudo_x_norm * 100}, ${n.pseudo_y_norm * 100})`}>
                                  <line x1="-1.5" y1="-1.5" x2="1.5" y2="1.5" stroke="#22d3ee" strokeWidth="0.65" />
                                  <line x1="1.5" y1="-1.5" x2="-1.5" y2="1.5" stroke="#22d3ee" strokeWidth="0.65" />
                                </g>
                                <circle cx={n.x_norm * 100} cy={n.y_norm * 100} r={1.8} fill={n.color || LANDMARK_COLORS[n.node_id]} stroke="#fff" strokeWidth="0.45" />
                              </g>
                            ))}
                          </svg>
                        </div>
                        <div className="max-h-96 overflow-y-auto text-[11px] font-mono">
                          <div className="font-sans text-xs font-bold mb-2">Model Prediction (○) vs Weak Otsu Pseudo-Prior (×)</div>
                          <table className="w-full text-left">
                            <thead className="text-[10px] uppercase text-[#8c98ad] border-b"><tr><th className="py-1">Joint</th><th>Pseudo</th><th>Predicted</th><th>Shift</th></tr></thead>
                            <tbody className="divide-y">
                              {nodes.map((n: any) => {
                                const shift = n.x_norm != null ? Math.hypot(n.x_norm - n.pseudo_x_norm, n.y_norm - n.pseudo_y_norm) : null;
                                return (
                                  <tr key={n.node_id}>
                                    <td className="py-1 font-sans truncate">{nodeDisplayNum(n, n.node_id, dispBase)}: {n.display_name}</td>
                                    <td>({n.pseudo_x_norm.toFixed(2)}, {n.pseudo_y_norm.toFixed(2)})</td>
                                    <td>({n.x_norm?.toFixed(2) ?? "—"}, {n.y_norm?.toFixed(2) ?? "—"})</td>
                                    <td>{shift != null ? `${(shift * 100).toFixed(1)}%` : "—"}</td>
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    )}

                    {/* MODE F: Spatial Dispersion & Raw Activation Charts */}
                    {viewMode === "charts" && (
                      <div className="space-y-4">
                        <div className="text-xs font-bold">Spatial Dispersion (σ_xy %) & Uncalibrated Raw Peak Activation Across 13 Landmarks</div>
                        <div className="h-64">
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={chartData}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                              <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                              <YAxis tick={{ fontSize: 10 }} />
                              <Tooltip />
                              <Legend wrapperStyle={{ fontSize: 11 }} />
                              <Bar dataKey="spreadPct" name="Spatial Spread σ_xy (%)" fill="#6378ec" />
                              <Bar dataKey="rawPeak" name="Raw Peak (Uncalibrated)" fill="#f97316" />
                              {lmData.ground_truth_available && <Bar dataKey="errPx" name="GT Error (px)" fill="#ef4444" />}
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Individual 13 Region Color Legend, Toggles & Coords */}
                  <div className="lg:col-span-4 bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 space-y-3">
                    <div className="flex items-center justify-between">
                      <h3 className="text-xs font-bold uppercase tracking-wider text-[#55637e] dark:text-slate-300">13 Anatomical Landmarks</h3>
                      <div className="flex gap-2 text-[11px]">
                        <button type="button" onClick={() => toggleAllNodes(true)} className="text-[#6378ec] font-bold">All</button>
                        <button type="button" onClick={() => toggleAllNodes(false)} className="text-[#8c98ad]">None</button>
                      </div>
                    </div>
                    <div className="text-[10px] text-[#8c98ad]">Click any region to inspect its isolated heatmap & anatomical definition.</div>
                    <div className="space-y-1.5 max-h-[26rem] overflow-y-auto pr-1 text-xs">
                      {nodes.map((n: any) => (
                        <div
                          key={n.node_id}
                          onClick={() => { setSelectedLmIdx(n.node_id); setViewMode("individual"); }}
                          className={`p-2 rounded-xl border cursor-pointer flex items-center justify-between gap-2 ${selectedLmIdx === n.node_id ? "border-[#6378ec] bg-[#edf0ff]/70 dark:bg-indigo-950/40" : visibleNodes[n.node_id] ? "border-[#e9edf5] bg-[#f7f9fd] dark:bg-slate-800/70 dark:border-slate-700" : "border-transparent opacity-50"}`}
                        >
                          <div className="flex items-center gap-2 min-w-0">
                            <button
                              type="button"
                              onClick={(e) => { e.stopPropagation(); setVisibleNodes((prev) => ({ ...prev, [n.node_id]: !prev[n.node_id] })); }}
                              className="p-0.5"
                              title="Toggle visibility"
                            >
                              {visibleNodes[n.node_id] ? <Eye className="w-3.5 h-3.5 text-[#6378ec]" /> : <EyeOff className="w-3.5 h-3.5 text-[#8c98ad]" />}
                            </button>
                            <span className="w-2.5 h-2.5 rounded-full flex-shrink-0" style={{ backgroundColor: n.color || LANDMARK_COLORS[n.node_id] }} />
                            <div className="truncate">
                              <div className="font-bold truncate">{nodeDisplayNum(n, n.node_id, dispBase)}. {n.display_name || n.name}</div>
                              <div className="text-[10px] font-mono text-[#8c98ad]">
                                norm ({n.x_norm?.toFixed(2) ?? "—"}, {n.y_norm?.toFixed(2) ?? "—"}) · orig ({n.x_orig_px ?? "—"}, {n.y_orig_px ?? "—"})
                              </div>
                            </div>
                          </div>
                          <div className="text-right font-mono flex-shrink-0">
                            <div className="text-[10px] font-bold text-indigo-700 dark:text-indigo-300" title="Uncalibrated raw heatmap peak activation">
                              pk {n.raw_peak_activation != null ? n.raw_peak_activation.toFixed(2) : "—"}
                            </div>
                            <div className="text-[9px] text-[#8c98ad]">σ {n.spatial_std_norm != null ? n.spatial_std_norm.toFixed(3) : "—"}</div>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* 13 Individual Channel Heatmaps */}
                  {channels.length > 0 && (
                    <div className="lg:col-span-12 bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
                      <h3 className="text-sm font-bold text-[#1a253c] dark:text-slate-100 mb-3">
                        Per-Channel Heatmap Activations ({lmData.heatmap_shape?.join("×")}) — Raw Peaks Are Uncalibrated
                      </h3>
                      <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-7 gap-3">
                        {channels.map((ch: any) => (
                          <div
                            key={ch.node_id}
                            onClick={() => { setSelectedLmIdx(ch.node_id); setViewMode("individual"); }}
                            style={{ borderColor: selectedLmIdx === ch.node_id ? (ch.color || LANDMARK_COLORS[ch.node_id]) : undefined }}
                            className={`rounded-xl border-2 p-2 text-center space-y-1 cursor-pointer transition ${selectedLmIdx === ch.node_id ? "shadow-sm" : "border-[#e9edf5] dark:border-slate-800"}`}
                          >
                            <img src={ch.overlay_b64} alt={ch.name} className="w-full aspect-square object-cover rounded-lg bg-black" />
                            <div className="text-[10px] font-bold truncate flex items-center justify-center gap-1">
                              <span className="w-2 h-2 rounded-full inline-block flex-shrink-0" style={{ backgroundColor: ch.color || LANDMARK_COLORS[ch.node_id] }} />
                              <span className="truncate">{nodeDisplayNum(ch, ch.node_id, dispBase)}: {ch.display_name || ch.name}</span>
                            </div>
                            <div className="text-[10px] font-mono text-[#8c98ad]">
                              Raw Pk: {ch.raw_peak_activation ?? ch.peak_intensity} · σ {ch.spatial_std_norm ?? "—"}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </div>
            );
          })()}
        </>
      )}

      {/* ANATOMICAL GRAPH ATTENTION VIEW */}
      {mode === "graph" && (
        <>
          <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800 flex flex-wrap items-center justify-between gap-4 text-xs">
            <div className="flex items-center gap-2">
              <span className="font-bold text-[#8c98ad]">GAT Layer:</span>
              {[0, 1].map((l) => (
                <button key={l} type="button" onClick={() => setLayerIdx(l)} className={`px-3 py-1 rounded-lg font-bold ${layerIdx === l ? "bg-[#6378ec] text-white" : "border border-[#e2e8f0] dark:border-slate-700"}`}>
                  Layer {l + 1}
                </button>
              ))}
            </div>
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="font-bold text-[#8c98ad] mr-1">Attention Head:</span>
              {[-1, 0, 1, 2, 3].map((h) => (
                <button key={h} type="button" onClick={() => setHeadIdx(h)} className={`px-2.5 py-1 rounded-lg font-bold ${headIdx === h ? "bg-[#142042] text-white" : "border border-[#e2e8f0] dark:border-slate-700"}`}>
                  {h < 0 ? "Mean (4 Heads)" : `Head ${h + 1}`}
                </button>
              ))}
            </div>
          </div>

          {loadingGat || !gatData ? (
            <div className="p-12 text-center text-xs text-[#8c98ad]">Extracting 13×13 GAT attention matrices from {activeRunId}...</div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              {/* Interactive Hand Graph Canvas */}
              <div className="lg:col-span-6 bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 space-y-3">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-bold flex items-center gap-1.5"><Network className="w-4 h-4 text-[#6378ec]" /> 13-Node Skeletal Graph ({gatData.edges?.length ?? 20} Undirected Edges)</span>
                  <span className="font-mono text-[#78859b]">Pred {gatData.predicted_bone_age_months}m (Ref {gatData.reference_bone_age_months ?? "—"}m)</span>
                </div>
                <div className="relative bg-black rounded-xl overflow-hidden aspect-square">
                  <img src={gatData.clahe_b64} alt="Graph X-ray" className="w-full h-full object-contain opacity-75" />
                  <svg ref={graphSvgRef} viewBox="0 0 100 100" className="absolute inset-0 w-full h-full">
                    {(gatData.edges || []).map(([u, v]: [number, number], ei: number) => {
                      const nu = gatData.nodes?.[u];
                      const nv = gatData.nodes?.[v];
                      if (!nu || !nv || nu.x_norm == null || nv.x_norm == null) return null;
                      const w = attnMatrix.length ? 0.5 * ((attnMatrix[u]?.[v] || 0) + (attnMatrix[v]?.[u] || 0)) : 0.1;
                      const activeEdge = selectedNode === null || selectedNode === u || selectedNode === v;
                      return (
                        <line
                          key={ei}
                          x1={nu.x_norm * 100}
                          y1={nu.y_norm * 100}
                          x2={nv.x_norm * 100}
                          y2={nv.y_norm * 100}
                          stroke={activeEdge ? "#38bdf8" : "#475569"}
                          strokeOpacity={activeEdge ? Math.min(1, 0.35 + w * 2.5) : 0.2}
                          strokeWidth={0.4 + Math.min(2.4, w * 7)}
                        />
                      );
                    })}
                    {(gatData.nodes || []).map((n: any) => {
                      if (n.x_norm == null) return null;
                      const isSel = selectedNode === n.node_id;
                      const radius = 1.6 + Math.min(1.6, (n.readout_weight || 0) * 14);
                      return (
                        <g key={n.node_id} onClick={() => setSelectedNode(n.node_id)} className="cursor-pointer">
                          <circle
                            cx={n.x_norm * 100}
                            cy={n.y_norm * 100}
                            r={radius}
                            fill={isSel ? "#22c55e" : "#f97316"}
                            stroke="#ffffff"
                            strokeWidth={isSel ? 0.7 : 0.45}
                          />
                          <text x={n.x_norm * 100 + 2.2} y={n.y_norm * 100 + 1} fill="#fef08a" fontSize="3.0" fontWeight="bold">
                            {nodeDisplayNum(n, n.node_id, gatData.display_index_base)}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>
                {selectedNode !== null && gatData.nodes?.[selectedNode] && (
                  <div className="p-3 rounded-xl bg-[#f7f9fd] dark:bg-slate-800/70 text-xs space-y-1">
                    <div className="font-bold text-[#1a253c] dark:text-slate-100">
                      Selected Node: {nodeDisplayNum(gatData.nodes[selectedNode], selectedNode, gatData.display_index_base)}. {gatData.nodes[selectedNode].display_name || ANAT_DISPLAY[gatData.nodes[selectedNode].name] || gatData.nodes[selectedNode].name}
                    </div>
                    <div className="text-[11px] font-mono text-[#55637e] dark:text-slate-300">
                      Readout weight: {gatData.nodes[selectedNode].readout_weight?.toFixed(4)} | Self-attention α({nodeDisplayNum(gatData.nodes[selectedNode], selectedNode, gatData.display_index_base)},{nodeDisplayNum(gatData.nodes[selectedNode], selectedNode, gatData.display_index_base)}): {attnMatrix[selectedNode]?.[selectedNode]?.toFixed(3) ?? "N/A"}
                    </div>
                    <div className="text-[11px] flex flex-wrap gap-2 pt-1">
                      {(gatData.edges || [])
                        .filter(([u, v]: [number, number]) => u === selectedNode || v === selectedNode)
                        .map(([u, v]: [number, number]) => {
                          const nb = u === selectedNode ? v : u;
                          const nbNode = gatData.nodes?.[nb];
                          const nbDisp = nodeDisplayNum(nbNode, nb, gatData.display_index_base);
                          const nbLabel = nbNode?.display_name || nbNode?.name?.split("_")[0] || nb;
                          const w = attnMatrix[selectedNode]?.[nb] ?? 0;
                          return (
                            <span key={nb} className="px-2 py-0.5 rounded bg-indigo-50 dark:bg-indigo-950 text-indigo-700 dark:text-indigo-200 font-mono">
                              ↔ {nbDisp} ({nbLabel}): {w.toFixed(3)}
                            </span>
                          );
                        })}
                    </div>
                  </div>
                )}
              </div>

              {/* Right: 13x13 Attention Matrix Heatmap + FiLM Norms */}
              <div className="lg:col-span-6 space-y-6">
                <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
                  <h3 className="text-sm font-bold text-[#1a253c] dark:text-slate-100 mb-2">
                    13×13 Attention Matrix ({attnMatrix.length ? `Layer ${layerIdx + 1} · ${headIdx < 0 ? "Mean" : `Head ${headIdx + 1}`}` : "No GAT in Selected Variant"})
                  </h3>
                  {attnMatrix.length > 0 ? (
                    <div className="overflow-x-auto">
                      <table className="border-collapse text-[9px] font-mono mx-auto">
                        <thead>
                          <tr>
                            <th className="p-1"></th>
                            {attnMatrix.map((_, j) => (
                              <th key={j} className="p-1 text-[#8c98ad]">{nodeDisplayNum(gatData.nodes?.[j], j, gatData.display_index_base)}</th>
                            ))}
                          </tr>
                        </thead>
                        <tbody>
                          {attnMatrix.map((row, i) => {
                            const rowLbl = nodeDisplayNum(gatData.nodes?.[i], i, gatData.display_index_base);
                            return (
                            <tr key={i}>
                              <td className={`p-1 font-bold ${selectedNode === i ? "text-[#6378ec]" : "text-[#8c98ad]"}`}>{rowLbl}</td>
                              {row.map((val, j) => {
                                const colLbl = nodeDisplayNum(gatData.nodes?.[j], j, gatData.display_index_base);
                                const alpha = Math.min(1, Math.max(0.04, val * 1.8));
                                return (
                                  <td
                                    key={j}
                                    title={`α(${rowLbl}←${colLbl}) = ${val.toFixed(4)}`}
                                    onClick={() => setSelectedNode(i)}
                                    style={{ backgroundColor: `rgba(79, 70, 229, ${val > 0 ? alpha : 0.03})` }}
                                    className={`w-6 h-6 text-center cursor-pointer border border-white/20 ${alpha > 0.5 ? "text-white font-bold" : "text-slate-600 dark:text-slate-300"}`}
                                  >
                                    {val > 0.01 ? val.toFixed(2).replace("0.", ".") : ""}
                                  </td>
                                );
                              })}
                            </tr>
                          );
                          })}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <div className="py-8 text-center text-xs text-[#8c98ad]">GAT layer disabled in this ablation variant (`− GAT` uses uniform node pooling).</div>
                  )}
                </div>

                <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-sm font-bold text-[#1a253c] dark:text-slate-100">Per-Node FiLM Feature Conditioning ({gatData.sex})</h3>
                    {filmNormData.length > 0 && (
                      <div className="flex gap-1 text-[11px]">
                        <button type="button" onClick={() => setFilmView("norms")} className={`px-2.5 py-1 rounded-lg font-bold ${filmView === "norms" ? "bg-[#6378ec] text-white" : "border border-[#e2e8f0] dark:border-slate-700"}`}>Norms (M vs F)</button>
                        <button type="button" onClick={() => setFilmView("params")} className={`px-2.5 py-1 rounded-lg font-bold ${filmView === "params" ? "bg-[#6378ec] text-white" : "border border-[#e2e8f0] dark:border-slate-700"}`}>Node γ &amp; β</button>
                      </div>
                    )}
                  </div>
                  {gatData?.film?.gamma_summary && (
                    <div className="flex flex-wrap gap-2 text-[10px] font-mono text-[#55637e] dark:text-slate-300">
                      <span className="px-2 py-0.5 rounded bg-[#f7f9fd] dark:bg-slate-800">γ mean {gatData.film.gamma_summary.mean} [{gatData.film.gamma_summary.min}, {gatData.film.gamma_summary.max}]</span>
                      <span className="px-2 py-0.5 rounded bg-[#f7f9fd] dark:bg-slate-800">β mean {gatData.film.beta_summary?.mean} [{gatData.film.beta_summary?.min}, {gatData.film.beta_summary?.max}]</span>
                      {gatData.film.sex_comparison && (
                        <span className="px-2 py-0.5 rounded bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-200">
                          Counterfactual Age: M {gatData.film.sex_comparison.male_pred_months}m vs F {gatData.film.sex_comparison.female_pred_months}m
                        </span>
                      )}
                    </div>
                  )}
                  {filmNormData.length > 0 ? (
                    <div className="h-52">
                      <ResponsiveContainer width="100%" height="100%">
                        {filmView === "norms" ? (
                          <BarChart data={filmNormData}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                            <XAxis dataKey="name" tick={{ fontSize: 9 }} angle={-25} textAnchor="end" height={45} />
                            <YAxis tick={{ fontSize: 10 }} />
                            <Tooltip />
                            <Legend wrapperStyle={{ fontSize: 11 }} />
                            <Bar dataKey="pre" name="Pre-FiLM ||v||" fill="#94a3b8" />
                            {gatData?.film?.sex_comparison ? (
                              <>
                                <Bar dataKey="maleNorm" name="Post-FiLM Male" fill="#2563eb" />
                                <Bar dataKey="femaleNorm" name="Post-FiLM Female" fill="#ec4899" />
                              </>
                            ) : (
                              <Bar dataKey="post" name="Post-FiLM ||v'||" fill="#6378ec" />
                            )}
                          </BarChart>
                        ) : (
                          <BarChart data={filmNormData}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                            <XAxis dataKey="name" tick={{ fontSize: 9 }} angle={-25} textAnchor="end" height={45} />
                            <YAxis tick={{ fontSize: 10 }} />
                            <Tooltip />
                            <Legend wrapperStyle={{ fontSize: 11 }} />
                            <Bar dataKey="gammaMean" name="Mean γ (Scale)" fill="#6378ec" />
                            <Bar dataKey="betaMean" name="Mean β (Shift)" fill="#f97316" />
                          </BarChart>
                        )}
                      </ResponsiveContainer>
                    </div>
                  ) : (
                    <div className="py-6 text-center text-xs text-[#8c98ad]">FiLM disabled in selected variant (`− FiLM`).</div>
                  )}
                </div>
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
};
