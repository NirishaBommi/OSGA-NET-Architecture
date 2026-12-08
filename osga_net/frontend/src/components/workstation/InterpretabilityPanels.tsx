import React, { useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts";
import { Download, Eye, EyeOff, Network, Sliders, ZoomIn, ZoomOut, RotateCcw } from "lucide-react";
import { fetchDatasetSamples, fetchLandmarksInspection, fetchGraphAttention } from "../../services/api";

const ANAT_DISPLAY: Record<string, string> = {
  radius_distal: "0. Distal Radius",
  ulna_distal: "1. Distal Ulna",
  carpal_scaphoid_lunate: "2. Carpal (Radial/Scaphoid-Lunate)",
  carpal_capitate: "3. Carpal (Central/Capitate)",
  carpal_hamate: "4. Carpal (Hamate)",
  carpal_triquetrum: "5. Carpal (Ulnar/Triquetrum)",
  mc1_epiphysis: "6. Metacarpal I",
  mc2_epiphysis: "7. Metacarpal II",
  mc3_epiphysis: "8. Metacarpal III",
  mc4_epiphysis: "9. Metacarpal IV",
  mc5_epiphysis: "10. Metacarpal V",
  phalanx_thumb_prox: "11. Phalanx Thumb (Prox.)",
  phalanx_mid_prox: "12. Phalanx Middle (Prox.)",
};

interface Props {
  mode: "landmarks" | "graph";
  activeRunId: string;
  initialSampleId?: string;
}

export const InterpretabilityPanels: React.FC<Props> = ({ mode, activeRunId, initialSampleId }) => {
  const [sampleId, setSampleId] = useState(initialSampleId || "");
  const [sexOverride, setSexOverride] = useState<string>("");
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
  const graphSvgRef = useRef<SVGSVGElement | null>(null);

  const { data: testSamples } = useQuery({
    queryKey: ["interpretabilitySamples"],
    queryFn: () => fetchDatasetSamples({ split: "test", page: 1, limit: 20 }),
  });

  const activeId = sampleId || initialSampleId || testSamples?.samples?.[0]?.id || "";

  const { data: lmData, isLoading: loadingLm, error: lmError } = useQuery({
    queryKey: ["landmarksInspect", activeId, activeRunId, sexOverride],
    queryFn: () => fetchLandmarksInspection(activeId, activeRunId, sexOverride || undefined),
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
    return (gatData.nodes || []).map((n: any, idx: number) => ({
      name: n.name.replace("carpal_", "c_").replace("_epiphysis", ""),
      pre: gatData.film.pre_film_norm[idx],
      post: gatData.film.post_film_norm[idx],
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
          <p className="text-xs text-[#8c98ad] mt-1">
            {mode === "landmarks"
              ? `Real soft-argmax localization (${lmData?.heatmap_shape?.join("×") || "13×48×48"}) from checkpoint ${activeRunId}. Pseudo-landmarks come strictly from Otsu bounding-box heuristics.`
              : `Real 2-layer × 4-head GAT attention coefficients extracted from ${activeRunId} forward pass over 20 anatomical edges.`}
          </p>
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
          <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800 flex flex-wrap items-center justify-between gap-4 text-xs">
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
                Show Otsu Pseudo-Landmarks
              </label>
            </div>
          </div>

          {loadingLm || !lmData ? (
            <div className="p-12 text-center text-xs text-[#8c98ad]">Extracting 13 landmark heatmaps from {activeRunId}...</div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              {/* Side-by-side Original vs Overlay */}
              <div className="lg:col-span-8 bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <div className="text-xs font-bold mb-2 text-[#55637e] dark:text-slate-300">Original Preprocessed CLAHE ({lmData.img_size}×{lmData.img_size})</div>
                  <div className="bg-black rounded-xl overflow-hidden aspect-square flex items-center justify-center relative">
                    <img
                      src={lmData.clahe_b64}
                      alt="Original"
                      style={{ transform: `scale(${zoom}) translate(${pan.x}px, ${pan.y}px)` }}
                      className="w-full h-full object-contain transition-transform"
                    />
                  </div>
                </div>
                <div>
                  <div className="text-xs font-bold mb-2 text-[#55637e] dark:text-slate-300">Combined Heatmap & Landmark Overlay</div>
                  <div className="bg-black rounded-xl overflow-hidden aspect-square relative">
                    <img
                      src={lmData.clahe_b64}
                      alt="X-ray"
                      style={{ transform: `scale(${zoom}) translate(${pan.x}px, ${pan.y}px)` }}
                      className="absolute inset-0 w-full h-full object-contain transition-transform"
                    />
                    {lmData.composite_heatmap_b64 && (
                      <img
                        src={lmData.composite_heatmap_b64}
                        alt="Heatmap"
                        style={{ opacity, transform: `scale(${zoom}) translate(${pan.x}px, ${pan.y}px)` }}
                        className="absolute inset-0 w-full h-full object-contain transition-transform"
                      />
                    )}
                    <svg
                      viewBox="0 0 100 100"
                      style={{ transform: `scale(${zoom}) translate(${pan.x}px, ${pan.y}px)` }}
                      className="absolute inset-0 w-full h-full pointer-events-none transition-transform"
                    >
                      {(lmData.nodes || []).map((n: any) => visibleNodes[n.node_id] && (
                        <g key={n.node_id}>
                          {showPseudo && (
                            <g transform={`translate(${n.pseudo_x_norm * 100}, ${n.pseudo_y_norm * 100})`}>
                              <line x1="-1.5" y1="-1.5" x2="1.5" y2="1.5" stroke="#22d3ee" strokeWidth="0.6" />
                              <line x1="1.5" y1="-1.5" x2="-1.5" y2="1.5" stroke="#22d3ee" strokeWidth="0.6" />
                            </g>
                          )}
                          {n.x_norm !== null && (
                            <>
                              <circle cx={n.x_norm * 100} cy={n.y_norm * 100} r={1.8} fill="rgba(249,115,22,0.8)" stroke="#fff" strokeWidth="0.5" />
                              <text x={n.x_norm * 100 + 2} y={n.y_norm * 100 + 1} fill="#fef08a" fontSize="3.2" fontWeight="bold">{n.node_id}</text>
                            </>
                          )}
                        </g>
                      ))}
                    </svg>
                  </div>
                </div>
              </div>

              {/* Individual 13 Region Toggles & Confidences */}
              <div className="lg:col-span-4 bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 space-y-3">
                <div className="flex items-center justify-between">
                  <h3 className="text-xs font-bold uppercase tracking-wider text-[#55637e] dark:text-slate-300">13 Anatomical Landmarks</h3>
                  <div className="flex gap-2 text-[11px]">
                    <button type="button" onClick={() => toggleAllNodes(true)} className="text-[#6378ec] font-bold">All</button>
                    <button type="button" onClick={() => toggleAllNodes(false)} className="text-[#8c98ad]">None</button>
                  </div>
                </div>
                <div className="space-y-1.5 max-h-96 overflow-y-auto pr-1 text-xs">
                  {(lmData.nodes || []).map((n: any) => (
                    <div
                      key={n.node_id}
                      onClick={() => setVisibleNodes((prev) => ({ ...prev, [n.node_id]: !prev[n.node_id] }))}
                      className={`p-2 rounded-xl border cursor-pointer flex items-center justify-between ${visibleNodes[n.node_id] ? "border-[#d8e0f5] bg-[#f7f9fd] dark:bg-slate-800/70 dark:border-slate-700" : "border-transparent opacity-50"}`}
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        {visibleNodes[n.node_id] ? <Eye className="w-3.5 h-3.5 text-[#6378ec]" /> : <EyeOff className="w-3.5 h-3.5" />}
                        <div className="truncate">
                          <div className="font-bold truncate">{ANAT_DISPLAY[n.name] || n.name}</div>
                          <div className="text-[10px] font-mono text-[#8c98ad]">
                            Pred ({n.x_norm?.toFixed(2) ?? "—"}, {n.y_norm?.toFixed(2) ?? "—"}) · Wt {n.readout_weight?.toFixed(3)}
                          </div>
                        </div>
                      </div>
                      <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded bg-indigo-50 dark:bg-indigo-950 text-indigo-700 dark:text-indigo-300">
                        {n.confidence !== null ? n.confidence.toFixed(2) : "—"}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              {/* 13 Individual Channel Heatmaps */}
              {lmData.heatmap_channels?.length > 0 && (
                <div className="lg:col-span-12 bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
                  <h3 className="text-sm font-bold text-[#1a253c] dark:text-slate-100 mb-3">Per-Channel Heatmap Activations ({lmData.heatmap_shape?.join("×")})</h3>
                  <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-7 gap-3">
                    {lmData.heatmap_channels.map((ch: any) => (
                      <div key={ch.node_id} className="rounded-xl border border-[#e9edf5] dark:border-slate-800 p-2 text-center space-y-1">
                        <img src={ch.overlay_b64} alt={ch.name} className="w-full aspect-square object-cover rounded-lg bg-black" />
                        <div className="text-[10px] font-bold truncate">{ch.node_id}: {ch.name}</div>
                        <div className="text-[10px] font-mono text-[#8c98ad]">Peak: {ch.peak_intensity}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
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
                            {n.node_id}
                          </text>
                        </g>
                      );
                    })}
                  </svg>
                </div>
                {selectedNode !== null && gatData.nodes?.[selectedNode] && (
                  <div className="p-3 rounded-xl bg-[#f7f9fd] dark:bg-slate-800/70 text-xs space-y-1">
                    <div className="font-bold text-[#1a253c] dark:text-slate-100">
                      Selected Node: {ANAT_DISPLAY[gatData.nodes[selectedNode].name] || gatData.nodes[selectedNode].name}
                    </div>
                    <div className="text-[11px] font-mono text-[#55637e] dark:text-slate-300">
                      Readout weight: {gatData.nodes[selectedNode].readout_weight?.toFixed(4)} | Self-attention α({selectedNode},{selectedNode}): {attnMatrix[selectedNode]?.[selectedNode]?.toFixed(3) ?? "N/A"}
                    </div>
                    <div className="text-[11px] flex flex-wrap gap-2 pt-1">
                      {(gatData.edges || [])
                        .filter(([u, v]: [number, number]) => u === selectedNode || v === selectedNode)
                        .map(([u, v]: [number, number]) => {
                          const nb = u === selectedNode ? v : u;
                          const w = attnMatrix[selectedNode]?.[nb] ?? 0;
                          return (
                            <span key={nb} className="px-2 py-0.5 rounded bg-indigo-50 dark:bg-indigo-950 text-indigo-700 dark:text-indigo-200 font-mono">
                              ↔ {nb} ({gatData.nodes?.[nb]?.name.split("_")[0]}): {w.toFixed(3)}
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
                            {attnMatrix.map((_, j) => <th key={j} className="p-1 text-[#8c98ad]">{j}</th>)}
                          </tr>
                        </thead>
                        <tbody>
                          {attnMatrix.map((row, i) => (
                            <tr key={i}>
                              <td className={`p-1 font-bold ${selectedNode === i ? "text-[#6378ec]" : "text-[#8c98ad]"}`}>{i}</td>
                              {row.map((val, j) => {
                                const alpha = Math.min(1, Math.max(0.04, val * 1.8));
                                return (
                                  <td
                                    key={j}
                                    title={`α(${i}←${j}) = ${val.toFixed(4)}`}
                                    onClick={() => setSelectedNode(i)}
                                    style={{ backgroundColor: `rgba(79, 70, 229, ${val > 0 ? alpha : 0.03})` }}
                                    className={`w-6 h-6 text-center cursor-pointer border border-white/20 ${alpha > 0.5 ? "text-white font-bold" : "text-slate-600 dark:text-slate-300"}`}
                                  >
                                    {val > 0.01 ? val.toFixed(2).replace("0.", ".") : ""}
                                  </td>
                                );
                              })}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  ) : (
                    <div className="py-8 text-center text-xs text-[#8c98ad]">GAT layer disabled in this ablation variant (`− GAT` uses uniform node pooling).</div>
                  )}
                </div>

                <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
                  <h3 className="text-sm font-bold text-[#1a253c] dark:text-slate-100 mb-2">Per-Node FiLM Feature Conditioning ({gatData.sex})</h3>
                  {filmNormData.length > 0 ? (
                    <div className="h-52">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={filmNormData}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                          <XAxis dataKey="name" tick={{ fontSize: 9 }} angle={-25} textAnchor="end" height={45} />
                          <YAxis tick={{ fontSize: 10 }} />
                          <Tooltip />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="pre" name="Pre-FiLM ||v||" fill="#94a3b8" />
                          <Bar dataKey="post" name="Post-FiLM ||v'||" fill="#6378ec" />
                        </BarChart>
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
