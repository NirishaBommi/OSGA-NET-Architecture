import React, { useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  BarChart, Bar, LineChart, Line, AreaChart, Area, XAxis, YAxis,
  CartesianGrid, Tooltip, Legend, ResponsiveContainer,
} from "recharts";
import {
  Activity, AlertTriangle, ArrowRight, BarChart3, CheckCircle2, Clock, Cpu,
  Database, FileSpreadsheet, FileText, Flame, Grid, History, Layers, Loader2,
  Menu, Moon, Network, Scale, Settings, Sliders, Sparkles, Sun, Target, Upload, X,
} from "lucide-react";

import {
  fetchDashboardOverview, fetchModelStatus, fetchModelArchitecture,
  fetchTrainingHistory, fetchCheckpoints, fetchDatasetSamples,
  runDirectPredict, datasetImageUrl,
} from "../services/api";
import { PredictionResult } from "../types";

import { DatasetExplorerPanel } from "../components/workstation/DatasetExplorerPanel";
import { TrainingPanels } from "../components/workstation/TrainingPanels";
import { InterpretabilityPanels } from "../components/workstation/InterpretabilityPanels";
import { AnalyticsPanels } from "../components/workstation/AnalyticsPanels";
import { ExperimentsAndExportPanels } from "../components/workstation/ExperimentsAndExportPanels";

type TabId =
  | "overview" | "dataset" | "architecture"
  | "stage1" | "stage2" | "monitor"
  | "landmarks" | "graph" | "analyze"
  | "evaluation" | "ablations" | "subgroups" | "uncertainty" | "baselines"
  | "experiments" | "export" | "settings";

const NAV_GROUPS: Array<{ title: string; items: Array<{ id: TabId; label: string; icon: any }> }> = [
  {
    title: "Workspace & Data",
    items: [
      { id: "overview", label: "1. Overview", icon: Grid },
      { id: "dataset", label: "2. Dataset Explorer", icon: Database },
      { id: "architecture", label: "3. Model Architecture", icon: Layers },
    ],
  },
  {
    title: "Training Pipeline",
    items: [
      { id: "stage1", label: "4. Stage 1 – Pretraining", icon: Flame },
      { id: "stage2", label: "5. Stage 2 – Joint Train", icon: Activity },
      { id: "monitor", label: "6. Live Monitor", icon: Cpu },
    ],
  },
  {
    title: "Interpretability & Inference",
    items: [
      { id: "landmarks", label: "7. Landmarks (13)", icon: Target },
      { id: "graph", label: "8. Graph Attention", icon: Network },
      { id: "analyze", label: "9. Bone Age Prediction", icon: FileText },
    ],
  },
  {
    title: "Evaluation & Statistics",
    items: [
      { id: "evaluation", label: "10. Model Evaluation", icon: BarChart3 },
      { id: "ablations", label: "11. Ablation Study", icon: Sliders },
      { id: "subgroups", label: "12. Subgroup Analysis", icon: Scale },
      { id: "uncertainty", label: "13. Uncertainty Calib.", icon: Sparkles },
      { id: "baselines", label: "14. Baselines & Bootstrap", icon: Activity },
    ],
  },
  {
    title: "Records & Publication",
    items: [
      { id: "experiments", label: "15. Experiment History", icon: History },
      { id: "export", label: "16. Paper Results & Export", icon: FileSpreadsheet },
      { id: "settings", label: "17. System Settings", icon: Settings },
    ],
  },
];

const ARCH_NODE_NAMES = [
  "Distal Radius", "Distal Ulna",
  "Carpal (Scaphoid-Lunate)", "Carpal (Capitate)", "Carpal (Hamate)", "Carpal (Triquetrum)",
  "Metacarpal I", "Metacarpal II", "Metacarpal III", "Metacarpal IV", "Metacarpal V",
  "Phalanx Thumb (Prox.)", "Phalanx Middle (Prox.)",
];

export const ResearchWorkstation: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [darkMode, setDarkMode] = useState(false);
  const [activeRunId, setActiveRunId] = useState("ablation_osga_full");
  const [evalSplit, setEvalSplit] = useState<"val" | "test">("test");
  const [xaiSampleId, setXaiSampleId] = useState<string>("");

  // Architecture selected layer
  const [selectedLayerId, setSelectedLayerId] = useState<string>("landmark_head");

  // Prediction State
  const [inputMode, setInputMode] = useState<"upload" | "dataset">("upload");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>("");
  const [selectedCkptPath, setSelectedCkptPath] = useState<string>("");
  const [patientSex, setPatientSex] = useState<"male" | "female">("female");
  const [chronYears, setChronYears] = useState<string>("");
  const [showOverlay, setShowOverlay] = useState(true);
  const [predResult, setPredResult] = useState<PredictionResult | null>(null);
  const [predError, setPredError] = useState<string | null>(null);
  const [predicting, setPredicting] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const { data: overview } = useQuery({
    queryKey: ["dashboardOverview", activeRunId],
    queryFn: () => fetchDashboardOverview(activeRunId),
    refetchInterval: 8000,
  });

  const { data: runHistoryResp } = useQuery({
    queryKey: ["overviewRunHistory", activeRunId],
    queryFn: () => fetchTrainingHistory(activeRunId),
  });

  const { data: modelStatus } = useQuery({
    queryKey: ["modelStatus"],
    queryFn: fetchModelStatus,
    refetchInterval: 10000,
  });

  const { data: archData } = useQuery({
    queryKey: ["modelArch"],
    queryFn: fetchModelArchitecture,
    enabled: activeTab === "architecture",
  });

  const { data: ckptsData } = useQuery({
    queryKey: ["allCheckpoints"],
    queryFn: fetchCheckpoints,
  });

  const { data: testSampleList } = useQuery({
    queryKey: ["predictDatasetSamples"],
    queryFn: () => fetchDatasetSamples({ split: "test", page: 1, limit: 25 }),
    enabled: activeTab === "analyze",
  });

  const dsSummary = overview?.dataset;
  const trainStatus = overview?.training;
  const resInfo = overview?.resources;
  const experiments = overview?.experiments || [];
  const runHistory = runHistoryResp?.history || [];
  const evalMetrics = evalSplit === "val" ? overview?.evaluation_val : overview?.evaluation_test;
  const isTrained = modelStatus?.checkpoint_loaded ?? false;
  const isTrainingActive = String(trainStatus?.status || "").startsWith("running");

  const splitDistChart = useMemo(() => {
    if (!dsSummary?.splits) return [];
    return ["train", "val", "test"]
      .filter((s) => dsSummary.splits[s])
      .map((s) => ({
        name: s.toUpperCase(),
        Male: dsSummary.splits[s].male_count,
        Female: dsSummary.splits[s].female_count,
      }));
  }, [dsSummary]);

  const expPerfChart = useMemo(() => {
    return experiments
      .filter((e: any) => e.test_mae !== null || e.best_val_mae !== null)
      .slice(0, 8)
      .map((e: any) => ({
        name: e.experiment_id.replace("ablation_", ""),
        ValMAE: e.best_val_mae,
        TestMAE: e.test_mae,
      }));
  }, [experiments]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files?.[0]) {
      const f = e.target.files[0];
      setSelectedFile(f);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(URL.createObjectURL(f));
      setPredResult(null);
      setPredError(null);
    }
  };

  const activeDatasetSampleId = selectedDatasetId || testSampleList?.samples?.[0]?.id || "";
  const activeDatasetSampleObj = (testSampleList?.samples || []).find((s: any) => s.id === activeDatasetSampleId);

  const handlePredict = async () => {
    setPredicting(true);
    setPredError(null);
    try {
      const chron = chronYears.trim() ? Number(chronYears) : null;
      const res = await runDirectPredict({
        file: inputMode === "upload" ? selectedFile : null,
        sample_id: inputMode === "dataset" ? activeDatasetSampleId : null,
        sex: patientSex,
        chronological_age: chron,
        ckpt_path: selectedCkptPath || null,
      });
      setPredResult(res);
    } catch (err: any) {
      setPredError(err.message || "Prediction failed");
    } finally {
      setPredicting(false);
    }
  };

  const predDistChart = useMemo(() => {
    const dist = predResult?.prediction?.probability_distribution;
    if (!dist || !dist.length) return [];
    return dist.map((p, idx) => ({ month: idx + 1, prob: Number((p * 100).toFixed(3)) }));
  }, [predResult]);

  const selectedLayerObj = archData?.layers?.find((l) => l.id === selectedLayerId) || archData?.layers?.[0];

  const handleJumpXai = (sid: string, sex: "male" | "female", tab: "landmarks" | "graph" | "analyze") => {
    setXaiSampleId(sid);
    setSelectedDatasetId(sid);
    setPatientSex(sex);
    if (tab === "analyze") setInputMode("dataset");
    setActiveTab(tab);
  };

  return (
    <div className={darkMode ? "dark" : ""}>
      <div className="flex flex-1 min-h-screen bg-[#f7f9fd] dark:bg-slate-950 text-[#202d48] dark:text-slate-100 font-sans antialiased">
        {sidebarOpen && (
          <div className="fixed inset-0 bg-[#101522]/40 z-20 md:hidden" onClick={() => setSidebarOpen(false)} />
        )}

        {/* Left Sidebar Navigation (All 17 Views) */}
        <aside className={`w-64 fixed inset-y-0 left-0 bg-white dark:bg-slate-900 border-r border-[#e9edf5] dark:border-slate-800 p-4 flex flex-col z-30 shadow-sm overflow-y-auto transition-transform duration-200 ${sidebarOpen ? "translate-x-0" : "-translate-x-full"} md:translate-x-0`}>
          <div className="flex items-center justify-between pb-4 px-2 border-b border-[#f0f2f8] dark:border-slate-800">
            <div className="flex items-center gap-2.5">
              <div className="w-9 h-9 rounded-xl bg-[#101522] flex items-center justify-center text-white font-bold text-base shadow-sm">OS</div>
              <div>
                <div className="font-extrabold text-base tracking-tight text-[#142042] dark:text-white">OSGA<span className="text-[#6378ec]">-Net</span></div>
                <div className="text-[10px] font-semibold text-[#8c98ad]">Research Workstation</div>
              </div>
            </div>
            <button type="button" onClick={() => setSidebarOpen(false)} className="md:hidden p-1 text-[#78859b] rounded-lg">
              <X className="w-4 h-4" />
            </button>
          </div>

          <nav className="flex-1 space-y-4 mt-4">
            {NAV_GROUPS.map((grp) => (
              <div key={grp.title}>
                <div className="text-[10px] font-bold tracking-widest text-[#a7b0c1] uppercase px-2 mb-1.5">{grp.title}</div>
                <div className="space-y-0.5">
                  {grp.items.map((item) => {
                    const Icon = item.icon;
                    const active = activeTab === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => { setActiveTab(item.id); setSidebarOpen(false); }}
                        className={`w-full flex items-center gap-2.5 px-2.5 py-2 rounded-xl font-semibold text-xs text-left transition-all ${
                          active
                            ? "bg-[#edf0ff] dark:bg-indigo-950/60 text-[#5b6de0] dark:text-indigo-300 font-bold"
                            : "text-[#64748b] dark:text-slate-400 hover:bg-[#f4f6ff] dark:hover:bg-slate-800"
                        }`}
                      >
                        <Icon className="w-3.5 h-3.5 flex-shrink-0" />
                        <span className="truncate">{item.label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </nav>

          <div className="mt-4 pt-3 border-t border-[#f0f2f8] dark:border-slate-800 text-[10px] text-[#8492b0] flex items-center justify-between px-2">
            <span>Device: {resInfo?.device?.toUpperCase() || "CPU"}</span>
            <span>v2.0 IEEE Suite</span>
          </div>
        </aside>

        {/* Main Content */}
        <div className="md:ml-64 flex-1 flex flex-col min-w-0">
          {/* Top Navigation Bar */}
          <header className="h-16 bg-white dark:bg-slate-900 border-b border-[#e9edf5] dark:border-slate-800 flex items-center justify-between px-4 sm:px-6 z-20 sticky top-0 gap-3">
            <div className="flex items-center gap-2 min-w-0">
              <button type="button" onClick={() => setSidebarOpen(true)} className="md:hidden p-2 -ml-1 rounded-lg">
                <Menu className="w-5 h-5" />
              </button>
              <span className="px-2.5 py-1 rounded-lg bg-amber-50 dark:bg-amber-950/40 border border-amber-200 dark:border-amber-800 text-[10px] font-bold text-amber-800 dark:text-amber-300 truncate">
                {dsSummary?.split_protocol || "Development Split (10,214 / 1,262 / 1,135)"}
              </span>
            </div>

            <div className="flex items-center gap-2.5">
              {/* Persistent Run Selector */}
              <select
                value={activeRunId}
                onChange={(e) => setActiveRunId(e.target.value)}
                title="Active Experiment Run"
                className="px-2.5 py-1.5 rounded-xl border border-[#e2e8f0] dark:border-slate-700 bg-[#f8fafc] dark:bg-slate-800 text-xs font-bold max-w-[165px]"
              >
                {experiments.length > 0 ? experiments.map((e: any) => (
                  <option key={e.experiment_id} value={e.experiment_id}>{e.experiment_id}</option>
                )) : (
                  <option value={activeRunId}>{activeRunId}</option>
                )}
              </select>

              <button
                type="button"
                onClick={() => setEvalSplit((s) => (s === "test" ? "val" : "test"))}
                className="hidden sm:inline-flex px-2.5 py-1.5 rounded-xl border border-[#e2e8f0] dark:border-slate-700 text-xs font-bold uppercase"
                title="Toggle validation vs test split"
              >
                Split: {evalSplit}
              </button>

              {isTrainingActive ? (
                <button type="button" onClick={() => setActiveTab("monitor")} className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-[#edf0ff] text-[#5b6de0] animate-pulse">
                  Training Stg {trainStatus?.stage} ({trainStatus?.epoch}/{trainStatus?.total_epochs})
                </button>
              ) : isTrained ? (
                <span className="hidden md:inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-[#e6f8f3] text-[#2ba388]">
                  <CheckCircle2 className="w-3.5 h-3.5" /> Model Ready
                </span>
              ) : (
                <span className="hidden md:inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-bold bg-[#fff4e8] text-[#d48b3b]">
                  <Clock className="w-3.5 h-3.5" /> Pending Weights
                </span>
              )}

              <button type="button" onClick={() => setDarkMode((d) => !d)} className="p-2 rounded-xl border border-[#e2e8f0] dark:border-slate-700" aria-label="Toggle Dark Mode">
                {darkMode ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-[#55637e]" />}
              </button>
            </div>
          </header>

          {/* Main Content Body */}
          <main className="p-4 sm:p-6 md:p-8 pb-16 max-w-7xl mx-auto w-full flex-1">
            {/* 1. OVERVIEW DASHBOARD */}
            {activeTab === "overview" && (
              <div className="space-y-6">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                  <div>
                    <div className="text-xs font-bold text-[#7e8a9f] uppercase tracking-wider">OSGA-Net · RSNA Pediatric Bone Age Assessment</div>
                    <h1 className="text-2xl font-extrabold text-[#1a253c] dark:text-white mt-1">Dynamic Research Overview</h1>
                    <p className="text-xs text-[#8c98ad] mt-1">
                      Manifest total: <strong>{dsSummary?.total_samples?.toLocaleString() ?? "—"}</strong> labeled images
                      ({dsSummary?.splits?.train?.count?.toLocaleString() ?? 0} train / {dsSummary?.splits?.val?.count?.toLocaleString() ?? 0} val / {dsSummary?.splits?.test?.count?.toLocaleString() ?? 0} test · Official Table II ref: 14,236 = 12,611 / 1,425 / 200).
                    </p>
                  </div>
                  <div className="flex gap-2">
                    <button type="button" onClick={() => setActiveTab("analyze")} className="px-4 py-2 bg-[#6378ec] hover:bg-[#5267dc] text-white text-xs font-bold rounded-xl flex items-center gap-1.5">
                      Predict Bone Age <ArrowRight className="w-3.5 h-3.5" />
                    </button>
                    <button type="button" onClick={() => setActiveTab("export")} className="px-4 py-2 border border-[#e2e8f0] dark:border-slate-700 text-xs font-bold rounded-xl">
                      IEEE Export
                    </button>
                  </div>
                </div>

                {/* Live KPI Cards */}
                <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
                  {[
                    { lbl: "Active Run", val: activeRunId, sub: `Stage ${trainStatus?.stage || "—"} · Ep ${trainStatus?.epoch || 0}/${trainStatus?.total_epochs || 0}` },
                    { lbl: "Train / Val Loss", val: trainStatus?.last_train_loss ? Number(trainStatus.last_train_loss).toFixed(3) : "—", sub: `Val loss: ${trainStatus?.last_val_loss ? Number(trainStatus.last_val_loss).toFixed(3) : "—"}` },
                    { lbl: `Eval MAE (${evalSplit})`, val: evalMetrics?.overall?.mae ? `${evalMetrics.overall.mae.toFixed(2)}m` : "Pending", sub: `RMSE: ${evalMetrics?.overall?.rmse ? `${evalMetrics.overall.rmse.toFixed(2)}m` : "—"}` },
                    { lbl: "Best Checkpoint", val: modelStatus?.checkpoint_loaded ? "Loaded" : "Missing", sub: modelStatus?.checkpoint_path ? modelStatus.checkpoint_path.split(/[\\/]/).slice(-2).join("/") : "None" },
                    { lbl: "GPU / VRAM", val: `${resInfo?.gpu?.utilization_pct ?? 0}%`, sub: `${resInfo?.gpu?.memory_used_mb ?? 0}/${resInfo?.gpu?.memory_total_mb ?? 0} MB` },
                    { lbl: "CPU / RAM", val: `${resInfo?.cpu_percent ?? 0}%`, sub: `RAM ${resInfo?.ram_percent ?? 0}% · ${(trainStatus?.elapsed_sec ? `${(trainStatus.elapsed_sec / 60).toFixed(0)}m` : "0m")}` },
                  ].map((c) => (
                    <div key={c.lbl} className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800 shadow-xs">
                      <div className="text-[10px] font-bold uppercase text-[#8c98ad]">{c.lbl}</div>
                      <div className="text-lg font-extrabold mt-1 truncate">{c.val}</div>
                      <div className="text-[11px] text-[#78859b] mt-0.5 truncate">{c.sub}</div>
                    </div>
                  ))}
                </div>

                {/* Overview Dynamic Charts */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
                    <h3 className="text-sm font-bold mb-2">Training vs Validation Loss ({activeRunId})</h3>
                    <div className="h-60">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={runHistory}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                          <XAxis dataKey="epoch" tick={{ fontSize: 10 }} />
                          <YAxis tick={{ fontSize: 10 }} />
                          <Tooltip />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Line type="monotone" dataKey="train_loss" name="Train Loss" stroke="#4f46e5" strokeWidth={2} dot={false} />
                          <Line type="monotone" dataKey="val_loss" name="Val Loss" stroke="#10b981" strokeWidth={2} dot={false} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
                    <h3 className="text-sm font-bold mb-2">Validation MAE Across Epochs ({activeRunId})</h3>
                    <div className="h-60">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={runHistory.filter((h: any) => h.val_mae !== undefined)}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                          <XAxis dataKey="epoch" tick={{ fontSize: 10 }} />
                          <YAxis tick={{ fontSize: 10 }} />
                          <Tooltip />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Line type="monotone" dataKey="val_mae" name="Val MAE (months)" stroke="#2563eb" strokeWidth={2.5} dot={{ r: 2.5 }} />
                          <Line type="monotone" dataKey="val_rmse" name="Val RMSE (months)" stroke="#f97316" strokeDasharray="4 4" dot={false} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
                    <h3 className="text-sm font-bold mb-2">Dataset Split & Sex Balance (Verified Manifest)</h3>
                    <div className="h-56">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={splitDistChart}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                          <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                          <YAxis tick={{ fontSize: 10 }} />
                          <Tooltip />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="Male" fill="#2563eb" />
                          <Bar dataKey="Female" fill="#ec4899" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
                    <h3 className="text-sm font-bold mb-2">Experiment Performance History (MAE in months)</h3>
                    <div className="h-56">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={expPerfChart}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                          <XAxis dataKey="name" tick={{ fontSize: 9 }} angle={-18} textAnchor="end" height={45} />
                          <YAxis tick={{ fontSize: 10 }} />
                          <Tooltip />
                          <Legend wrapperStyle={{ fontSize: 11 }} />
                          <Bar dataKey="ValMAE" name="Val MAE" fill="#4f46e5" />
                          <Bar dataKey="TestMAE" name="Test MAE" fill="#10b981" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {/* 2. DATASET EXPLORER */}
            {activeTab === "dataset" && <DatasetExplorerPanel onSelectForXai={handleJumpXai} />}

            {/* 3. INTERACTIVE MODEL ARCHITECTURE */}
            {activeTab === "architecture" && (
              <div className="space-y-6">
                <div>
                  <div className="text-xs font-bold text-[#7e8a9f] uppercase tracking-wider">OSGA-Net / Verified Tensor Topology</div>
                  <h1 className="text-2xl font-extrabold text-[#1a253c] dark:text-white mt-1">Interactive Architecture Explorer</h1>
                  <p className="text-xs text-[#8c98ad] mt-1">
                    Click any module below to inspect true PyTorch tensor shapes, source file, equation, and parameter count ({archData?.total_params ? `${(archData.total_params / 1e6).toFixed(2)}M params` : "loading..."}).
                  </p>
                </div>

                <div className="p-4 rounded-2xl bg-indigo-50 dark:bg-indigo-950/40 border border-indigo-200 dark:border-indigo-800 text-xs text-indigo-900 dark:text-indigo-200">
                  <strong>Implemented Shape Disclosure:</strong> Input tensors are <strong>[B, 3, 384, 384]</strong> (grayscale replicated 3×) and <code className="font-mono">heat_head</code> outputs <strong>[B, 13, 48, 48]</strong> heatmaps (2× bilinear upsampling ×2), whereas earlier paper Table X notes stated 1×384×384 and 13×12×12. GAT uses pure PyTorch over 20 anatomical edges.
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  <div className="lg:col-span-6 space-y-2.5">
                    {(archData?.layers || []).map((layer, idx) => (
                      <button
                        key={layer.id}
                        type="button"
                        onClick={() => setSelectedLayerId(layer.id)}
                        className={`w-full text-left p-4 rounded-2xl border transition-all flex items-center justify-between ${
                          selectedLayerId === layer.id
                            ? "bg-[#edf0ff] dark:bg-indigo-950/60 border-[#6378ec] shadow-sm"
                            : "bg-white dark:bg-slate-900 border-[#e9edf5] dark:border-slate-800 hover:border-[#6378ec]/50"
                        }`}
                      >
                        <div>
                          <div className="text-[10px] font-bold uppercase text-[#6378ec]">Stage {idx + 1} · {layer.type}</div>
                          <div className="text-sm font-extrabold mt-0.5">{layer.name}</div>
                          <div className="text-[11px] font-mono text-[#78859b] mt-1">{layer.input_shape} → {layer.output_shape}</div>
                        </div>
                        <span className="text-xs font-mono font-bold text-[#55637e] dark:text-slate-300">
                          {layer.params ? `${(layer.params / 1e6).toFixed(2)}M` : "op"}
                        </span>
                      </button>
                    ))}
                  </div>

                  <div className="lg:col-span-6 bg-white dark:bg-slate-900 rounded-2xl p-6 border border-[#e9edf5] dark:border-slate-800 space-y-4">
                    {selectedLayerObj ? (
                      <>
                        <div className="text-xs font-bold uppercase text-[#6378ec]">{selectedLayerObj.type}</div>
                        <h3 className="text-xl font-extrabold">{selectedLayerObj.name}</h3>
                        <p className="text-xs text-[#55637e] dark:text-slate-300 leading-relaxed">{selectedLayerObj.description}</p>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs font-mono">
                          <div className="p-3 rounded-xl bg-[#f7f9fd] dark:bg-slate-800"><div className="text-[10px] text-[#8c98ad]">Input Shape</div><div className="font-bold mt-0.5">{selectedLayerObj.input_shape}</div></div>
                          <div className="p-3 rounded-xl bg-[#f7f9fd] dark:bg-slate-800"><div className="text-[10px] text-[#8c98ad]">Output Shape</div><div className="font-bold mt-0.5">{selectedLayerObj.output_shape}</div></div>
                        </div>
                        <div className="p-3 rounded-xl bg-slate-900 text-emerald-300 font-mono text-xs">{selectedLayerObj.equation}</div>
                        <div className="text-xs"><span className="text-[#8c98ad]">Source file:</span> <code className="font-mono font-bold text-[#6378ec]">{selectedLayerObj.source_file}</code></div>
                      </>
                    ) : (
                      <div className="text-xs text-[#8c98ad]">Select a module to inspect.</div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* 4, 5, 6. TRAINING & MONITOR */}
            {activeTab === "stage1" && <TrainingPanels mode="stage1" activeRunId={activeRunId} />}
            {activeTab === "stage2" && <TrainingPanels mode="stage2" activeRunId={activeRunId} />}
            {activeTab === "monitor" && <TrainingPanels mode="monitor" activeRunId={activeRunId} />}

            {/* 7, 8. LANDMARKS & GRAPH ATTENTION */}
            {activeTab === "landmarks" && <InterpretabilityPanels mode="landmarks" activeRunId={activeRunId} initialSampleId={xaiSampleId} />}
            {activeTab === "graph" && <InterpretabilityPanels mode="graph" activeRunId={activeRunId} initialSampleId={xaiSampleId} />}

            {/* 9. BONE AGE PREDICTION */}
            {activeTab === "analyze" && (
              <div className="space-y-6">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                  <div>
                    <div className="text-xs font-bold text-[#7e8a9f] uppercase tracking-wider">OSGA-Net / Real Model Inference</div>
                    <h1 className="text-2xl font-extrabold text-[#1a253c] dark:text-white mt-1">Interactive Bone Age Prediction</h1>
                    <p className="text-xs text-[#8c98ad] mt-1">Research Decision Support Only — Not validated as an autonomous clinical diagnosis.</p>
                  </div>
                  <div className="flex rounded-xl border border-[#e2e8f0] dark:border-slate-700 p-1 bg-white dark:bg-slate-900 text-xs">
                    <button type="button" onClick={() => setInputMode("upload")} className={`px-3 py-1 rounded-lg font-bold ${inputMode === "upload" ? "bg-[#6378ec] text-white" : "text-[#78859b]"}`}>Upload X-ray</button>
                    <button type="button" onClick={() => setInputMode("dataset")} className={`px-3 py-1 rounded-lg font-bold ${inputMode === "dataset" ? "bg-[#6378ec] text-white" : "text-[#78859b]"}`}>RSNA Test Sample</button>
                  </div>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  <div className="lg:col-span-5 space-y-4">
                    <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 space-y-4">
                      {inputMode === "upload" ? (
                        <div>
                          <input ref={fileInputRef} type="file" accept="image/png,image/jpeg" onChange={handleFileChange} className="hidden" />
                          <div
                            onClick={() => fileInputRef.current?.click()}
                            className="border-2 border-dashed border-[#cbd5e1] dark:border-slate-700 rounded-2xl h-64 flex flex-col items-center justify-center cursor-pointer overflow-hidden bg-[#f8fafc] dark:bg-slate-950 relative"
                          >
                            {previewUrl ? (
                              <>
                                <img src={previewUrl} alt="Upload" className="max-h-full max-w-full object-contain" />
                                {showOverlay && predResult?.landmarks && (
                                  <svg viewBox="0 0 100 100" className="absolute inset-0 w-full h-full pointer-events-none">
                                    {predResult.landmarks.map((lm) => (
                                      <circle key={lm.node_id} cx={lm.x_norm * 100} cy={lm.y_norm * 100} r={1.8} fill="#f97316" stroke="#fff" strokeWidth="0.5" />
                                    ))}
                                  </svg>
                                )}
                              </>
                            ) : (
                              <>
                                <Upload className="w-8 h-8 text-[#6378ec] mb-2" />
                                <div className="text-xs font-bold">Click to upload hand X-ray (PNG/JPEG)</div>
                              </>
                            )}
                          </div>
                        </div>
                      ) : (
                        <div className="space-y-3">
                          <select value={activeDatasetSampleId} onChange={(e) => setSelectedDatasetId(e.target.value)} className="w-full px-3 py-2 rounded-xl border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-800 text-xs">
                            {(testSampleList?.samples || []).map((s: any) => (
                              <option key={s.id} value={s.id}>Test ID #{s.id} ({s.sex}, Ref {s.boneage_months}m)</option>
                            ))}
                          </select>
                          {activeDatasetSampleId && (
                            <div className="bg-black rounded-xl h-56 flex items-center justify-center relative overflow-hidden">
                              <img src={datasetImageUrl(activeDatasetSampleId, "clahe", 384)} alt={activeDatasetSampleId} className="max-h-full object-contain" />
                              {showOverlay && predResult?.landmarks && (
                                <svg viewBox="0 0 100 100" className="absolute inset-0 w-full h-full pointer-events-none">
                                  {predResult.landmarks.map((lm) => (
                                    <circle key={lm.node_id} cx={lm.x_norm * 100} cy={lm.y_norm * 100} r={1.8} fill="#f97316" stroke="#fff" strokeWidth="0.5" />
                                  ))}
                                </svg>
                              )}
                            </div>
                          )}
                        </div>
                      )}

                      <div className="space-y-3 text-xs">
                        <div className="flex items-center justify-between">
                          <span className="font-bold text-[#55637e] dark:text-slate-300">Checkpoint</span>
                          <label className="flex items-center gap-1.5 cursor-pointer"><input type="checkbox" checked={showOverlay} onChange={(e) => setShowOverlay(e.target.checked)} /> Overlay 13 Landmarks</label>
                        </div>
                        <select value={selectedCkptPath} onChange={(e) => setSelectedCkptPath(e.target.value)} className="w-full px-3 py-2 rounded-xl border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-800">
                          <option value="">Active Default ({modelStatus?.checkpoint_path?.split(/[\\/]/).slice(-2).join("/") || "None"})</option>
                          {(ckptsData?.checkpoints || []).map((c: any) => (
                            <option key={c.path} value={c.path}>{c.label} {c.val_mae ? `(val ${c.val_mae.toFixed(2)}m)` : ""}</option>
                          ))}
                        </select>

                        <div className="grid grid-cols-2 gap-3">
                          <div>
                            <label className="block font-bold mb-1">Patient Sex</label>
                            <div className="grid grid-cols-2 gap-1.5">
                              {(["female", "male"] as const).map((s) => (
                                <button key={s} type="button" onClick={() => setPatientSex(s)} className={`py-2 rounded-xl font-bold capitalize border ${patientSex === s ? "bg-[#6378ec] text-white border-[#6378ec]" : "border-[#e2e8f0] dark:border-slate-700"}`}>{s}</button>
                              ))}
                            </div>
                          </div>
                          <div>
                            <label className="block font-bold mb-1">Chron. Age (yrs, optional)</label>
                            <input type="number" step="0.1" value={chronYears} onChange={(e) => setChronYears(e.target.value)} placeholder="e.g. 11.5" className="w-full px-3 py-2 rounded-xl border border-[#e2e8f0] dark:border-slate-700 bg-transparent" />
                          </div>
                        </div>

                        <button
                          type="button"
                          onClick={handlePredict}
                          disabled={predicting || (inputMode === "upload" && !selectedFile) || (inputMode === "dataset" && !activeDatasetSampleId)}
                          className="w-full py-2.5 rounded-xl bg-[#6378ec] hover:bg-[#5267dc] text-white font-bold flex items-center justify-center gap-2 disabled:opacity-50"
                        >
                          {predicting ? <Loader2 className="w-4 h-4 animate-spin" /> : null}
                          {predicting ? "Running OSGA-Net..." : "Predict Bone Age"}
                        </button>
                      </div>
                    </div>
                  </div>

                  <div className="lg:col-span-7 space-y-4">
                    {predError && (
                      <div className="p-4 rounded-2xl bg-rose-50 border border-rose-200 text-rose-800 text-xs flex items-start gap-2">
                        <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5" />
                        <div><strong>Inference Blocked / Error:</strong> {predError}</div>
                      </div>
                    )}

                    {predResult ? (
                      <>
                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                          <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
                            <div className="text-[10px] font-bold uppercase text-[#8c98ad]">Expected Bone Age</div>
                            <div className="text-2xl font-extrabold text-[#6378ec] mt-1">{predResult.prediction.bone_age_months.toFixed(1)} mo</div>
                            <div className="text-xs font-bold text-[#55637e] dark:text-slate-300">{predResult.prediction.bone_age_formatted}</div>
                          </div>
                          <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
                            <div className="text-[10px] font-bold uppercase text-[#8c98ad]">Dispersion (σ / σ²)</div>
                            <div className="text-2xl font-extrabold mt-1">±{predResult.uncertainty.standard_deviation.toFixed(1)}m</div>
                            <div className="text-xs text-[#78859b]">Var = {predResult.uncertainty.variance.toFixed(1)} mo²</div>
                          </div>
                          <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
                            <div className="text-[10px] font-bold uppercase text-[#8c98ad]">95% Mass Interval</div>
                            <div className="text-xl font-extrabold font-mono mt-1">{predResult.uncertainty.central_95_mass_interval_months[0].toFixed(0)}–{predResult.uncertainty.central_95_mass_interval_months[1].toFixed(0)}m</div>
                            <div className="text-xs text-[#78859b]">Peak bin: {predResult.prediction.most_probable_age_months}m</div>
                          </div>
                          <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
                            <div className="text-[10px] font-bold uppercase text-[#8c98ad]">Chron / Ref Diff</div>
                            <div className="text-xl font-extrabold mt-1">
                              {predResult.prediction.difference_from_chronological_months !== null
                                ? `${predResult.prediction.difference_from_chronological_months >= 0 ? "+" : ""}${predResult.prediction.difference_from_chronological_months}m`
                                : (activeDatasetSampleObj && inputMode === "dataset"
                                    ? `${(predResult.prediction.bone_age_months - activeDatasetSampleObj.boneage_months).toFixed(1)}m vs Ref`
                                    : "N/A")}
                            </div>
                            <div className="text-xs text-[#78859b] truncate">{predResult.model.checkpoint_id}</div>
                          </div>
                        </div>

                        <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
                          <h3 className="text-sm font-bold mb-2">228-Month Ordinal Probability Distribution (%)</h3>
                          <div className="h-52">
                            <ResponsiveContainer width="100%" height="100%">
                              <AreaChart data={predDistChart}>
                                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                                <XAxis dataKey="month" tick={{ fontSize: 10 }} />
                                <YAxis tick={{ fontSize: 10 }} unit="%" />
                                <Tooltip />
                                <Area type="monotone" dataKey="prob" name="Probability (%)" stroke="#4f46e5" fill="#c7d2fe" />
                              </AreaChart>
                            </ResponsiveContainer>
                          </div>
                        </div>

                        <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800 grid grid-cols-2 sm:grid-cols-3 gap-2 text-[11px]">
                          {(predResult.landmarks || []).map((lm) => (
                            <div key={lm.node_id} className="p-2 rounded-lg bg-[#f7f9fd] dark:bg-slate-800 flex justify-between">
                              <span className="font-bold truncate">{ARCH_NODE_NAMES[lm.node_id] || lm.name}</span>
                              <span className="font-mono text-[#6378ec]">wt {((predResult.readout_weights?.[lm.name] || 0) * 100).toFixed(1)}%</span>
                            </div>
                          ))}
                        </div>
                      </>
                    ) : (
                      <div className="bg-white dark:bg-slate-900 rounded-2xl p-12 border border-[#e9edf5] dark:border-slate-800 text-center text-xs text-[#8c98ad]">
                        Select or upload a radiograph and click <strong>Predict Bone Age</strong> to compute 228-bin probabilities, 13 landmarks, and GAT attention.
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* 10..14 EVALUATION, ABLATIONS, SUBGROUPS, UNCERTAINTY, BASELINES */}
            {(activeTab === "evaluation" || activeTab === "ablations" || activeTab === "subgroups" || activeTab === "uncertainty" || activeTab === "baselines") && (
              <AnalyticsPanels mode={activeTab} activeRunId={activeRunId} split={evalSplit} onSplitChange={setEvalSplit} />
            )}

            {/* 15..17 EXPERIMENTS, PAPER EXPORT, SETTINGS */}
            {(activeTab === "experiments" || activeTab === "export" || activeTab === "settings") && (
              <ExperimentsAndExportPanels
                mode={activeTab}
                activeRunId={activeRunId}
                split={evalSplit}
                onSelectRun={setActiveRunId}
                onNavigateTab={(t) => setActiveTab(t as TabId)}
              />
            )}
          </main>
        </div>
      </div>
    </div>
  );
};
