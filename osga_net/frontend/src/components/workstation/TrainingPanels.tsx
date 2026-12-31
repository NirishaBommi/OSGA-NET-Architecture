import React, { useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
} from "recharts";
import { Activity, AlertTriangle, CheckCircle2, Cpu, HardDrive, Pause, Play, Radio, Square } from "lucide-react";
import {
  startStage1Training, startStage2Training, pauseTraining, resumeTraining, stopTraining,
  fetchTrainingStatus, fetchTrainingHistory, fetchCheckpoints,
  fetchSystemResources, fetchLandmarksInspection, fetchDatasetSamples,
} from "../../services/api";

interface StagePanelProps {
  mode: "stage1" | "stage2" | "monitor";
  activeRunId: string;
}

export const TrainingPanels: React.FC<StagePanelProps> = ({ mode, activeRunId }) => {
  const [runTarget, setRunTarget] = useState(mode === "stage1" ? "stage1_workstation" : "stage2_workstation");
  const [epochs, setEpochs] = useState(mode === "stage1" ? 10 : 30);
  const [batchSize, setBatchSize] = useState(8);
  const [accumSteps, setAccumSteps] = useState(4);
  const [lr, setLr] = useState(0.00015);
  const [modelName, setModelName] = useState("osga");
  const [variant, setVariant] = useState("full");
  const [heatMode, setHeatMode] = useState<"standard" | "multiscale">("multiscale");
  const [landmarkScheme, setLandmarkScheme] = useState<"rus13" | "legacy13">("rus13");
  const [landmarkSource, setLandmarkSource] = useState<"template" | "csv" | "none">("template");
  const [initCkpt, setInitCkpt] = useState("");
  const [busy, setBusy] = useState(false);
  const [wsConnected, setWsConnected] = useState(false);
  const [wsNotice, setWsNotice] = useState<string | null>(null);
  const [liveStatus, setLiveStatus] = useState<any | null>(null);
  const [previewSampleId, setPreviewSampleId] = useState<string>("");

  const { data: statusData, refetch: refetchStatus } = useQuery({
    queryKey: ["trainingStatus"],
    queryFn: fetchTrainingStatus,
    refetchInterval: 2500,
  });

  const { data: histData, refetch: refetchHist } = useQuery({
    queryKey: ["trainingHistory", mode === "monitor" ? "" : activeRunId],
    queryFn: () => fetchTrainingHistory(mode === "monitor" ? undefined : activeRunId),
    refetchInterval: 4000,
  });

  const { data: ckptsData, refetch: refetchCkpts } = useQuery({
    queryKey: ["allCheckpoints"],
    queryFn: fetchCheckpoints,
    refetchInterval: 8000,
  });

  const { data: sysData } = useQuery({
    queryKey: ["systemResources"],
    queryFn: fetchSystemResources,
    refetchInterval: 4000,
  });

  const { data: valSamples } = useQuery({
    queryKey: ["stage1PreviewSamples"],
    queryFn: () => fetchDatasetSamples({ split: "val", page: 1, limit: 6 }),
    enabled: mode === "stage1",
  });

  const sampleIdToInspect = previewSampleId || valSamples?.samples?.[0]?.id || "";
  const { data: lmInspect } = useQuery({
    queryKey: ["stage1LandmarkPreview", sampleIdToInspect, activeRunId],
    queryFn: () => fetchLandmarksInspection(sampleIdToInspect, activeRunId),
    enabled: mode === "stage1" && !!sampleIdToInspect,
  });

  // WebSocket real-time subscriber
  useEffect(() => {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/training`);
    ws.onopen = () => setWsConnected(true);
    ws.onclose = () => setWsConnected(false);
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.type === "init" && msg.status) {
          setLiveStatus(msg.status);
        } else if (msg.type === "checkpoint_saved") {
          setWsNotice(`Saved checkpoint ${msg.checkpoint} (Epoch ${msg.epoch})`);
          refetchCkpts();
        } else if (msg.type === "status_change") {
          setWsNotice(`Training status -> ${msg.status}`);
          refetchStatus();
          refetchHist();
        } else if (msg.type === "epoch_end" && msg.summary) {
          setLiveStatus(msg.summary);
          refetchHist();
        } else if (msg.type === "batch_progress") {
          setLiveStatus((prev: any) => ({ ...(prev || {}), batch: msg.batch, total_batches: msg.total_batches, epoch: msg.epoch, stage: msg.stage }));
        }
      } catch {}
    };
    return () => ws.close();
  }, [refetchCkpts, refetchHist, refetchStatus]);

  const effectiveStatus = liveStatus || statusData || {};
  const isRunning = String(effectiveStatus.status || "").startsWith("running");
  const history = histData?.history || [];
  const s1History = history.filter((h: any) => h.stage === 1);
  const s2History = history.filter((h: any) => h.stage === 2);
  const pct = effectiveStatus.total_batches > 0
    ? Math.round((effectiveStatus.batch / effectiveStatus.total_batches) * 100)
    : (effectiveStatus.total_epochs > 0 ? Math.round((effectiveStatus.epoch / effectiveStatus.total_epochs) * 100) : 0);

  const handleStart = async () => {
    setBusy(true);
    try {
      if (mode === "stage1") {
        await startStage1Training({
          run_id: runTarget,
          epochs1: epochs,
          batch_size: batchSize,
          accum_steps: accumSteps,
          lr,
          init_ckpt: initCkpt || null,
          heat_mode: heatMode,
          landmark_scheme: landmarkScheme,
          landmark_source: landmarkSource,
        });
      } else {
        await startStage2Training({
          run_id: runTarget,
          model: modelName,
          variant: modelName === "osga" && variant !== "full" ? variant : null,
          epochs2: epochs,
          batch_size: batchSize,
          accum_steps: accumSteps,
          lr,
          init_ckpt: initCkpt || null,
          heat_mode: heatMode,
          landmark_scheme: landmarkScheme,
          landmark_source: variant === "no_landmark" ? "none" : landmarkSource,
        });
      }
      refetchStatus();
    } catch (e: any) {
      alert(e.message || "Failed to start training");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header + Controls */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="text-xs font-bold text-[#7e8a9f] uppercase tracking-wider">
            OSGA-Net / {mode === "stage1" ? "Stage 1 Pretraining" : mode === "stage2" ? "Stage 2 Joint Fine-Tuning" : "Live Telemetry"}
          </div>
          <h1 className="text-2xl font-extrabold text-[#1a253c] dark:text-slate-100 mt-1">
            {mode === "stage1" ? "Stage 1 — Landmark Heatmap Pretraining" : mode === "stage2" ? "Stage 2 — Joint Anatomical Fine-Tuning" : "Real-Time WebSocket Training Monitor"}
          </h1>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <span className={`px-3 py-1.5 rounded-full text-xs font-bold flex items-center gap-1.5 ${wsConnected ? "bg-emerald-50 text-emerald-700 border border-emerald-200" : "bg-slate-100 text-slate-600"}`}>
            <Radio className={`w-3.5 h-3.5 ${wsConnected ? "animate-pulse text-emerald-500" : ""}`} />
            {wsConnected ? "WS /ws/training Live" : "Polling Active"}
          </span>
          {mode !== "monitor" && (
            <button type="button" disabled={busy || isRunning} onClick={handleStart} className="px-4 py-2 rounded-xl bg-[#6378ec] hover:bg-[#5267dc] text-white text-xs font-bold flex items-center gap-1.5 disabled:opacity-50">
              <Play className="w-3.5 h-3.5" /> Start {mode === "stage1" ? "Stage 1" : "Stage 2"}
            </button>
          )}
          <button type="button" disabled={busy || !isRunning} onClick={() => pauseTraining().then(() => refetchStatus())} className="px-3 py-2 rounded-xl border border-[#e2e8f0] dark:border-slate-700 text-xs font-bold flex items-center gap-1 disabled:opacity-40">
            <Pause className="w-3.5 h-3.5" /> Pause
          </button>
          <button type="button" disabled={busy || effectiveStatus.status !== "paused"} onClick={() => resumeTraining(runTarget).then(() => refetchStatus())} className="px-3 py-2 rounded-xl border border-[#e2e8f0] dark:border-slate-700 text-xs font-bold disabled:opacity-40">
            Resume
          </button>
          <button type="button" disabled={busy || !isRunning} onClick={() => stopTraining().then(() => refetchStatus())} className="px-3 py-2 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-xs font-bold flex items-center gap-1 disabled:opacity-40">
            <Square className="w-3.5 h-3.5" /> Stop
          </button>
        </div>
      </div>

      {wsNotice && (
        <div className="p-3 rounded-xl bg-indigo-50 dark:bg-indigo-950/40 border border-indigo-200 dark:border-indigo-800 text-xs font-semibold text-indigo-800 dark:text-indigo-200 flex items-center justify-between">
          <span className="flex items-center gap-2"><CheckCircle2 className="w-4 h-4" /> {wsNotice}</span>
          <button type="button" onClick={() => setWsNotice(null)} className="text-[11px] underline">Dismiss</button>
        </div>
      )}

      {/* Parameter Form for Stage 1 / Stage 2 */}
      {mode !== "monitor" && (
        <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 shadow-xs grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-xs">
          <div>
            <label className="block font-bold text-[#8c98ad] mb-1">Run Output Dir</label>
            <input value={runTarget} onChange={(e) => setRunTarget(e.target.value)} className="w-full px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-transparent font-mono" />
          </div>
          {mode === "stage2" && (
            <>
              <div>
                <label className="block font-bold text-[#8c98ad] mb-1">Architecture</label>
                <select value={modelName} onChange={(e) => setModelName(e.target.value)} className="w-full px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-800">
                  <option value="osga">OSGA-Net</option>
                  <option value="resnet18">ResNet-18</option>
                  <option value="resnet50">ResNet-50</option>
                  <option value="effnet_concat">EffNet Concat</option>
                  <option value="effnet_xattn">EffNet XAttn</option>
                  <option value="attn_cnn">Attn-Guided CNN</option>
                  <option value="transformer">Two-Stage Transformer</option>
                </select>
              </div>
              {modelName === "osga" && (
                <div>
                  <label className="block font-bold text-[#8c98ad] mb-1">Variant</label>
                  <select value={variant} onChange={(e) => setVariant(e.target.value)} className="w-full px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-800">
                    <option value="full">Full OSGA-Net</option>
                    <option value="no_gat">− GAT</option>
                    <option value="no_film">− FiLM</option>
                    <option value="no_ordinal">− Ordinal Head</option>
                    <option value="no_landmark">− Landmark Head</option>
                  </select>
                </div>
              )}
            </>
          )}
          {(mode === "stage1" || modelName === "osga") && variant !== "no_landmark" && (
            <>
              <div>
                <label className="block font-bold text-[#8c98ad] mb-1">Detector Head</label>
                <select value={heatMode} onChange={(e) => setHeatMode(e.target.value as any)} className="w-full px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-800">
                  <option value="multiscale">Multiscale FPN+Coord</option>
                  <option value="standard">Standard (Legacy)</option>
                </select>
              </div>
              <div>
                <label className="block font-bold text-[#8c98ad] mb-1">Region Scheme</label>
                <select value={landmarkScheme} onChange={(e) => setLandmarkScheme(e.target.value as any)} className="w-full px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-800">
                  <option value="rus13">TW-RUS 13 (1–13 Chart)</option>
                  <option value="legacy13">Legacy 13 (Carpal+MC)</option>
                </select>
              </div>
              <div>
                <label className="block font-bold text-[#8c98ad] mb-1">Supervision</label>
                <select value={landmarkSource} onChange={(e) => setLandmarkSource(e.target.value as any)} className="w-full px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-800">
                  <option value="template">Otsu Template (Weak)</option>
                  <option value="csv">Expert CSV</option>
                  <option value="none">Unsupervised (None)</option>
                </select>
              </div>
            </>
          )}
          <div>
            <label className="block font-bold text-[#8c98ad] mb-1">Epochs</label>
            <input type="number" value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-transparent font-mono" />
          </div>
          <div>
            <label className="block font-bold text-[#8c98ad] mb-1">Batch × Accum</label>
            <div className="flex gap-1">
              <input type="number" value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} className="w-1/2 px-2 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-transparent font-mono" />
              <input type="number" value={accumSteps} onChange={(e) => setAccumSteps(Number(e.target.value))} className="w-1/2 px-2 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-transparent font-mono" />
            </div>
          </div>
          <div>
            <label className="block font-bold text-[#8c98ad] mb-1">Learning Rate</label>
            <input type="number" step="0.00005" value={lr} onChange={(e) => setLr(Number(e.target.value))} className="w-full px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-transparent font-mono" />
          </div>
          <div className="col-span-2 sm:col-span-1">
            <label className="block font-bold text-[#8c98ad] mb-1">{mode === "stage1" ? "Resume From" : "Init Stage 1/2 Ckpt"}</label>
            <select value={initCkpt} onChange={(e) => setInitCkpt(e.target.value)} className="w-full px-2 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-800">
              <option value="">ImageNet Fresh</option>
              {(ckptsData?.checkpoints || [])
                .filter((c: any) => c.run_id === "osga_full")
                .map((c: any) => (
                  <option key={c.path} value={c.path}>{c.label}</option>
                ))}
            </select>
          </div>
        </div>
      )}

      {/* Telemetry & System Resource Cards */}
      <div className="grid grid-cols-2 lg:grid-cols-6 gap-4">
        <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
          <div className="text-[10px] font-bold text-[#8c98ad] uppercase">Worker State</div>
          <div className="text-lg font-extrabold capitalize mt-1 text-[#1a253c] dark:text-slate-100">{effectiveStatus.status || "idle"}</div>
          <div className="text-[11px] text-[#78859b]">Run: {mode === "monitor" ? (effectiveStatus.run_id || activeRunId) : activeRunId}</div>
        </div>
        <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
          <div className="text-[10px] font-bold text-[#8c98ad] uppercase">Progress</div>
          <div className="text-lg font-extrabold mt-1 font-mono">{effectiveStatus.epoch || 0}/{effectiveStatus.total_epochs || 0} ({pct}%)</div>
          <div className="w-full bg-slate-200 dark:bg-slate-800 h-1.5 rounded-full mt-2 overflow-hidden">
            <div className="bg-[#6378ec] h-full transition-all" style={{ width: `${Math.min(100, pct)}%` }} />
          </div>
        </div>
        <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
          <div className="text-[10px] font-bold text-[#8c98ad] uppercase">Best Val MAE</div>
          <div className="text-lg font-extrabold mt-1 text-[#2ba388]">{effectiveStatus.best_mae ? `${effectiveStatus.best_mae.toFixed(2)} mo` : "—"}</div>
          <div className="text-[11px] text-[#78859b]">Stage {effectiveStatus.stage || "—"}</div>
        </div>
        <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
          <div className="text-[10px] font-bold text-[#8c98ad] uppercase flex items-center gap-1"><Cpu className="w-3 h-3" /> GPU / VRAM</div>
          <div className="text-lg font-extrabold mt-1">{sysData?.gpu?.utilization_pct ?? 0}%</div>
          <div className="text-[11px] text-[#78859b]">{sysData?.gpu?.memory_used_mb ?? 0}/{sysData?.gpu?.memory_total_mb ?? 0} MB {sysData?.gpu?.temperature_c ? `· ${sysData.gpu.temperature_c}°C` : ""}</div>
        </div>
        <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
          <div className="text-[10px] font-bold text-[#8c98ad] uppercase flex items-center gap-1"><Activity className="w-3 h-3" /> CPU / RAM</div>
          <div className="text-lg font-extrabold mt-1">{sysData?.cpu_percent ?? 0}%</div>
          <div className="text-[11px] text-[#78859b]">RAM {sysData?.ram_percent ?? 0}% ({Math.round((sysData?.ram_used_mb || 0) / 1024)}/{Math.round((sysData?.ram_total_mb || 0) / 1024)} GB)</div>
        </div>
        <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
          <div className="text-[10px] font-bold text-[#8c98ad] uppercase flex items-center gap-1"><HardDrive className="w-3 h-3" /> Elapsed Time</div>
          <div className="text-lg font-extrabold mt-1 font-mono">{effectiveStatus.elapsed_sec ? `${(effectiveStatus.elapsed_sec / 60).toFixed(1)} min` : "0.0 min"}</div>
          <div className="text-[11px] text-[#78859b]">Run history: {history.length} epochs</div>
        </div>
      </div>

      {effectiveStatus.error_message && (
        <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 flex-shrink-0" />
          <span>{effectiveStatus.error_message}</span>
        </div>
      )}

      {/* Stage-specific Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 shadow-xs">
          <h3 className="text-sm font-bold text-[#1a253c] dark:text-slate-100 mb-3">
            {mode === "stage1" ? `Stage 1 Heatmap MSE Curves (${activeRunId})` : `Loss Trajectory — KL & Heatmap Components (${mode === "monitor" ? (effectiveStatus.run_id || activeRunId) : activeRunId})`}
          </h3>
          <div className="h-64">
            {(mode === "stage1" ? s1History : history).length === 0 ? (
              <div className="h-full flex items-center justify-center text-xs text-[#8c98ad]">No logged epochs yet for this stage/run.</div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={mode === "stage1" ? s1History : history}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                  <XAxis dataKey="epoch" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line type="monotone" dataKey="train_loss" name="Train Total Loss" stroke="#4f46e5" strokeWidth={2} dot={{ r: 2.5 }} />
                  <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#10b981" strokeWidth={2} dot={false} />
                  {mode !== "stage1" && <Line type="monotone" dataKey="kl_loss" name="KL Loss" stroke="#f59e0b" strokeWidth={1.5} dot={false} />}
                  <Line type="monotone" dataKey={mode === "stage1" ? "val_heatmap_mse" : "heatmap_mse"} name={mode === "stage1" ? "Val Heatmap MSE" : "Heatmap Aux MSE"} stroke="#ec4899" strokeWidth={1.5} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 shadow-xs">
          <h3 className="text-sm font-bold text-[#1a253c] dark:text-slate-100 mb-3">
            {mode === "stage1" ? "Stage 1 Epoch Table" : "Validation MAE & RMSE Across Epochs"}
          </h3>
          {mode === "stage1" ? (
            <div className="max-h-64 overflow-y-auto">
              <table className="w-full text-xs text-left font-mono">
                <thead className="text-[10px] text-[#8c98ad] border-b border-[#e9edf5] dark:border-slate-800">
                  <tr><th className="py-2">Ep</th><th>Train MSE</th><th>Val MSE</th><th>Sec</th></tr>
                </thead>
                <tbody className="divide-y divide-[#f1f5f9] dark:divide-slate-800">
                  {s1History.map((h: any) => (
                    <tr key={h.epoch}>
                      <td className="py-1.5 font-bold">{h.epoch}</td>
                      <td>{Number(h.train_loss).toFixed(4)}</td>
                      <td>{h.val_heatmap_mse !== undefined ? Number(h.val_heatmap_mse).toFixed(4) : "—"}</td>
                      <td>{h.sec ?? h.duration_sec ?? "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="h-64">
              {s2History.length === 0 ? (
                <div className="h-full flex items-center justify-center text-xs text-[#8c98ad]">No Stage 2 validation epochs recorded yet.</div>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={s2History}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                    <XAxis dataKey="epoch" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line type="monotone" dataKey="val_mae" name="Val MAE (mo)" stroke="#2563eb" strokeWidth={2} dot={{ r: 2.5 }} />
                    <Line type="monotone" dataKey="val_rmse" name="Val RMSE (mo)" stroke="#f97316" strokeWidth={1.8} strokeDasharray="4 4" dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Stage 1 Visual Inspection (Real X-ray vs Otsu Template vs Predicted Heatmaps) */}
      {mode === "stage1" && (
        <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 shadow-xs space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-[#1a253c] dark:text-slate-100">Stage 1 Landmark Supervision & Heatmap Overlay</h3>
              <p className="text-[11px] text-[#8c98ad]">Otsu bounding-box pseudo-landmarks (weak supervision) vs predicted 13×48×48 heatmaps from {activeRunId}.</p>
            </div>
            <select value={sampleIdToInspect} onChange={(e) => setPreviewSampleId(e.target.value)} className="px-3 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 text-xs bg-white dark:bg-slate-800">
              {(valSamples?.samples || []).map((s: any) => (
                <option key={s.id} value={s.id}>Val RSNA #{s.id} ({s.sex}, {s.boneage_months}m)</option>
              ))}
            </select>
          </div>
          {lmInspect ? (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <div className="space-y-1.5">
                <div className="text-xs font-bold text-[#55637e] dark:text-slate-300">Original CLAHE X-ray</div>
                <img src={lmInspect.clahe_b64} alt="CLAHE" className="w-full h-64 object-contain bg-black rounded-xl" />
              </div>
              <div className="space-y-1.5">
                <div className="text-xs font-bold text-[#55637e] dark:text-slate-300">Predicted 13×48×48 Heatmap Overlay</div>
                {lmInspect.composite_heatmap_b64 ? (
                  <img src={lmInspect.composite_heatmap_b64} alt="Heatmap Overlay" className="w-full h-64 object-contain bg-black rounded-xl" />
                ) : (
                  <div className="h-64 bg-slate-100 rounded-xl flex items-center justify-center text-xs text-[#8c98ad]">No heatmap head in selected run</div>
                )}
              </div>
              <div className="space-y-1.5">
                <div className="text-xs font-bold text-[#55637e] dark:text-slate-300">Predicted Coordinates vs Otsu Pseudo-Landmarks</div>
                <div className="h-64 overflow-y-auto text-[11px] font-mono border border-[#e9edf5] dark:border-slate-800 rounded-xl p-2 space-y-1">
                  {lmInspect.nodes?.map((n: any) => (
                    <div key={n.node_id} className="flex justify-between py-0.5 border-b border-slate-100 dark:border-slate-800">
                      <span className="truncate font-sans font-semibold">{n.display_index ?? n.node_id}: {n.display_name || n.name}</span>
                      <span>({n.x_norm?.toFixed(2) ?? "—"}, {n.y_norm?.toFixed(2) ?? "—"}) | peak {n.raw_peak_activation ?? n.confidence ?? "—"}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="text-xs text-[#8c98ad]">Loading landmark preview...</div>
          )}
        </div>
      )}
    </div>
  );
};
