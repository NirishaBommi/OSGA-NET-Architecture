import React, { useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  BarChart, Bar, LineChart, Line, AreaChart, Area, XAxis, YAxis,
  CartesianGrid, Tooltip, Legend, ResponsiveContainer,
} from "recharts";
import {
  Activity, AlertTriangle, ArrowRight, BarChart3, CheckCircle2, Clock, Cpu,
  Database, FileText, Flame, Grid, Loader2,
  Menu, Moon, Network, Scale, Sliders, Sparkles, Sun, Target, Upload, X,
} from "lucide-react";

import {
  fetchDashboardOverview, fetchModelStatus,
  fetchTrainingHistory, fetchCheckpoints, fetchDatasetSamples,
  runDirectPredict, datasetImageUrl,
} from "../services/api";
import { PredictionResult } from "../types";

import { DatasetExplorerPanel } from "../components/workstation/DatasetExplorerPanel";
import { TrainingPanels } from "../components/workstation/TrainingPanels";
import { InterpretabilityPanels } from "../components/workstation/InterpretabilityPanels";
import { AnalyticsPanels } from "../components/workstation/AnalyticsPanels";

type TabId =
  | "overview" | "dataset"
  | "stage1" | "stage2" | "monitor"
  | "landmarks" | "graph" | "analyze"
  | "evaluation" | "ablations" | "subgroups" | "uncertainty";

const NAV_GROUPS: Array<{ title: string; items: Array<{ id: TabId; label: string; icon: any }> }> = [
  {
    title: "Workspace & Data",
    items: [
      { id: "overview", label: "1. Overview", icon: Grid },
      { id: "dataset", label: "2. Dataset Explorer", icon: Database },
    ],
  },
  {
    title: "Training Pipeline",
    items: [
      { id: "stage1", label: "3. Stage 1 – Pretraining", icon: Flame },
      { id: "stage2", label: "4. Stage 2 – Joint Train", icon: Activity },
      { id: "monitor", label: "5. Live Monitor", icon: Cpu },
    ],
  },
  {
    title: "Interpretability & Inference",
    items: [
      { id: "landmarks", label: "6. Landmarks (13)", icon: Target },
      { id: "graph", label: "7. Graph Attention", icon: Network },
      { id: "analyze", label: "8. Bone Age Prediction", icon: FileText },
    ],
  },
  {
    title: "Evaluation & Statistics",
    items: [
      { id: "evaluation", label: "9. Model Evaluation", icon: BarChart3 },
      { id: "ablations", label: "10. Ablation Study", icon: Sliders },
      { id: "subgroups", label: "11. Subgroup Analysis", icon: Scale },
      { id: "uncertainty", label: "12. Uncertainty Calib.", icon: Sparkles },
    ],
  },
];

const ALLOWED_DISPLAY_MODELS = new Set(["osga_ensemble_best", "osga_full"]);

interface Tab8CkptOption {
  path: string;
  label: string;
  scheme: "legacy13" | "rus13";
  schemeLabel: string;
  defaultImgSize: number;
  note: string;
}

const TAB8_CHECKPOINT_OPTIONS: Tab8CkptOption[] = [
  {
    path: "runs/osga_full/best.pt",
    label: "OSGA-Full — Legacy13",
    scheme: "legacy13",
    schemeLabel: "legacy13 (Paper 13-node scheme: 2 forearm, 4 carpal, 5 metacarpal, 2 phalanx)",
    defaultImgSize: 512,
    note: "Paper's intended 13-node anatomical definition (legacy13). Pre-STEP-4 template-supervised weights; known landmark collapse on validation images.",
  },
  {
    path: "runs/osga_rus13/best.pt",
    label: "OSGA-RUS13 — TW-RUS 13 (Template-Supervised)",
    scheme: "rus13",
    schemeLabel: "TW-RUS 13 (Alternative 13-node scheme, 0 carpals — NOT legacy13)",
    defaultImgSize: 384,
    note: "Alternative TW-RUS 13 node configuration (NOT equivalent to paper legacy13). Weak Otsu template supervision only; not expert-verified ground truth.",
  },
  {
    path: "runs/osga_advanced_mae38/local_384_rus13_v2_emd/best_joint.pt",
    label: "Local-384 RUS13 — Joint Model",
    scheme: "rus13",
    schemeLabel: "TW-RUS 13 (Alternative 13-node scheme, 0 carpals — NOT legacy13)",
    defaultImgSize: 384,
    note: "Alternative TW-RUS 13 configuration (NOT legacy13). 9 nodes supervised by Escobar-17 QA GT (points 3, 6–13); 4 unsupervised/masked nodes (points 1, 2, 4, 5) have no verified GT accuracy.",
  },
];

const ARCH_NODE_NAMES = [
  "Distal Radius", "Distal Ulna",
  "Scaphoid-Lunate Region", "Capitate", "Hamate", "Triquetrum",
  "First Metacarpal Epiphysis", "Second Metacarpal Epiphysis", "Third Metacarpal Epiphysis",
  "Fourth Metacarpal Epiphysis", "Fifth Metacarpal Epiphysis",
  "Thumb Proximal Phalanx", "Middle Finger Proximal Phalanx",
];

export const ResearchWorkstation: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [darkMode, setDarkMode] = useState(false);
  const [activeRunId, setActiveRunId] = useState("osga_ensemble_best");
  const [userPickedRun, setUserPickedRun] = useState(false);
  const [evalSplit, setEvalSplit] = useState<"val" | "test">("test");
  const [xaiSampleId, setXaiSampleId] = useState<string>("");

  // Prediction State
  const [inputMode, setInputMode] = useState<"upload" | "dataset">("upload");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [uploadDims, setUploadDims] = useState<{ w: number; h: number } | null>(null);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>("");
  const [selectedCkptPath, setSelectedCkptPath] = useState<string>("runs/osga_full/best.pt");
  const [overlayView, setOverlayView] = useState<"square" | "original">("square");
  const [patientSex, setPatientSex] = useState<"male" | "female">("female");
  const [chronYears, setChronYears] = useState<string>("");
  const [showOverlay, setShowOverlay] = useState(true);
  const [predResult, setPredResult] = useState<PredictionResult | null>(null);
  const [predCkptPath, setPredCkptPath] = useState<string | null>(null);
  const [predError, setPredError] = useState<string | null>(null);
  const [predicting, setPredicting] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const predReqSeqRef = useRef<number>(0);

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
  const selectableRuns = useMemo(() => {
    const filtered = experiments.filter((e: any) => ALLOWED_DISPLAY_MODELS.has(e.experiment_id));
    filtered.sort((a: any, b: any) =>
      a.experiment_id === "osga_ensemble_best" ? -1 : b.experiment_id === "osga_ensemble_best" ? 1 : 0,
    );
    return filtered.length > 0 ? filtered : [{ experiment_id: "osga_ensemble_best" }];
  }, [experiments]);

  const tab8Checkpoints = useMemo(() => {
    const ckList: any[] = ckptsData?.checkpoints || [];
    const normPath = (p: string) => p.replace(/\\/g, "/").toLowerCase();
    return TAB8_CHECKPOINT_OPTIONS.map((opt) => {
      const target = normPath(opt.path);
      const live = ckList.find((c: any) => {
        const cp = normPath(String(c.rel_path || c.path || ""));
        return cp === target || cp.endsWith("/" + target);
      });
      return {
        ...opt,
        exists: ckList.length === 0 ? null : Boolean(live),
        compatible: live?.compatible ?? null,
        loadError: live?.load_error ?? null,
        imgSize: live?.img_size ?? opt.defaultImgSize,
        valMae: live?.val_mae ?? null,
        liveScheme: live?.landmark_scheme ?? opt.scheme,
      };
    });
  }, [ckptsData]);

  const activeCkptOption = useMemo(
    () => tab8Checkpoints.find((c) => c.path === selectedCkptPath) || tab8Checkpoints[0],
    [tab8Checkpoints, selectedCkptPath],
  );

  useEffect(() => {
    if (userPickedRun || experiments.length === 0) return;
    const targetRun = experiments.find((e: any) => e.experiment_id === "osga_ensemble_best");
    if (targetRun && activeRunId !== "osga_ensemble_best") {
      setActiveRunId("osga_ensemble_best");
    }
  }, [experiments, userPickedRun, activeRunId]);
  const runHistory = runHistoryResp?.history || [];
  const singleCkptRunId = activeRunId === "osga_ensemble_best" ? "osga_rus13" : activeRunId;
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
      .filter((e: any) => ALLOWED_DISPLAY_MODELS.has(e.experiment_id))
      .filter((e: any) => e.test_mae !== null || e.best_val_mae !== null)
      .map((e: any) => ({
        name: e.experiment_id,
        ValMAE: e.best_val_mae,
        TestMAE: e.test_mae,
      }));
  }, [experiments]);

  const subgroupChartData = useMemo(() => {
    const strat = evalMetrics?.stratified;
    if (!strat) return [];
    const order: Array<[string, string]> = [
      ["male", "Male"],
      ["female", "Female"],
      ["younger_band", "Younger"],
      ["older_band", "Older"],
      ["younger_female", "Young-F"],
      ["older_female", "Old-F"],
      ["younger_male", "Young-M"],
      ["older_male", "Old-M"],
    ];
    return order
      .filter(([k]) => strat[k])
      .map(([k, lbl]) => ({
        name: lbl,
        MAE: Number((strat[k].mae ?? 0).toFixed(2)),
        RMSE: Number((strat[k].rmse ?? 0).toFixed(2)),
        Acc6: Number((strat[k].acc_6mo ?? 0).toFixed(1)),
        Acc12: Number((strat[k].acc_12mo ?? 0).toFixed(1)),
      }));
  }, [evalMetrics]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files?.[0]) {
      const f = e.target.files[0];
      const objUrl = URL.createObjectURL(f);
      setSelectedFile(f);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(objUrl);
      setUploadDims(null);
      setOverlayView("original");
      const probe = new Image();
      probe.onload = () => setUploadDims({ w: probe.naturalWidth, h: probe.naturalHeight });
      probe.src = objUrl;
      predReqSeqRef.current += 1;
      setPredResult(null);
      setPredCkptPath(null);
      setPredError(null);
    }
  };

  const activeDatasetSampleId = selectedDatasetId || testSampleList?.samples?.[0]?.id || "";
  const activeDatasetSampleObj = (testSampleList?.samples || []).find((s: any) => s.id === activeDatasetSampleId);

  const runPrediction = async (ckptOverride?: string, sexOverride?: "male" | "female") => {
    const ckptToUse = ckptOverride ?? selectedCkptPath;
    const sexToUse = sexOverride ?? patientSex;
    const meta = tab8Checkpoints.find((c) => c.path === ckptToUse);
    if (meta && meta.exists === false) {
      predReqSeqRef.current += 1;
      setPredResult(null);
      setPredCkptPath(null);
      setPredError(`Checkpoint file not found on server: ${ckptToUse}. No fallback checkpoint was used.`);
      return;
    }
    if (meta && meta.compatible === false) {
      predReqSeqRef.current += 1;
      setPredResult(null);
      setPredCkptPath(null);
      setPredError(`Checkpoint incompatible: ${ckptToUse} (${meta.loadError || "metadata verification failed"}).`);
      return;
    }
    const reqId = predReqSeqRef.current + 1;
    predReqSeqRef.current = reqId;
    setPredicting(true);
    setPredResult(null);
    setPredCkptPath(null);
    setPredError(null);
    try {
      const chron = chronYears.trim() ? Number(chronYears) : null;
      const res = await runDirectPredict({
        file: inputMode === "upload" ? selectedFile : null,
        sample_id: inputMode === "dataset" ? activeDatasetSampleId : null,
        sex: sexToUse,
        chronological_age: chron,
        ckpt_path: ckptToUse,
      });
      if (predReqSeqRef.current !== reqId) return;
      setPredResult(res);
      setPredCkptPath(ckptToUse);
    } catch (err: any) {
      if (predReqSeqRef.current !== reqId) return;
      setPredError(err.message || `Prediction failed for ${ckptToUse}`);
    } finally {
      if (predReqSeqRef.current === reqId) setPredicting(false);
    }
  };

  const handlePredict = () => runPrediction();

  const handleCheckpointChange = (newPath: string) => {
    setSelectedCkptPath(newPath);
    predReqSeqRef.current += 1;
    setPredResult(null);
    setPredCkptPath(null);
    setPredError(null);
    const hasReadyInput = (inputMode === "dataset" && !!activeDatasetSampleId) || (inputMode === "upload" && !!selectedFile);
    if (hasReadyInput) {
      void runPrediction(newPath);
    }
  };

  const predMatchesSelection = !!predResult && predCkptPath === selectedCkptPath;

  const tab8Qc = useMemo(() => {
    if (!predMatchesSelection || !predResult) return null;
    const lms = predResult.landmarks || [];
    const qc = predResult.quality_control;
    if (!qc || lms.length === 0) {
      return {
        state: "NOT_AVAILABLE" as const,
        reason: !qc
          ? "Backend response did not include quality_control payload for this prediction."
          : "Landmark predictions are missing from this response.",
        oobNodes: [] as Array<{ idx: number; name: string }>,
        nonFiniteNodes: [] as Array<{ idx: number; name: string }>,
        collapsedPairs: [] as Array<[number, number]>,
        missingCount: Math.max(0, 13 - lms.length),
        oobSet: new Set<number>(),
        collapsedSet: new Set<number>(),
        issues: [] as Array<{ code: string; severity: string; message: string; node_indices: number[] }>,
      };
    }

    const byNodeId = new Map<number, any>();
    for (const lm of lms) byNodeId.set(lm.node_id, lm);
    const nodeLabel = (nodeId: number) => {
      const lm = byNodeId.get(nodeId);
      const disp = lm?.display_index ?? nodeId;
      const nm = lm?.display_name || lm?.name || ARCH_NODE_NAMES[nodeId] || `node_${nodeId}`;
      return `${disp}: ${nm}`;
    };

    const issues = qc.issues || [];
    const oobIds = new Set<number>();
    const nonFiniteIds = new Set<number>();
    for (const lm of lms) {
      if (lm.in_bounds === false) oobIds.add(lm.node_id);
      if (
        !Number.isFinite(lm.x_norm) ||
        !Number.isFinite(lm.y_norm) ||
        !Number.isFinite(lm.x_orig_px) ||
        !Number.isFinite(lm.y_orig_px)
      ) {
        nonFiniteIds.add(lm.node_id);
      }
    }
    for (const iss of issues) {
      if (iss.code === "out_of_image_bounds") {
        for (const nid of iss.node_indices || []) oobIds.add(nid);
      }
      if (iss.code === "invalid_non_finite") {
        for (const nid of iss.node_indices || []) nonFiniteIds.add(nid);
      }
    }

    // Recompute exact collapsed pairs (distance < 1.2% in normalized [0,1] space, matching osga/landmarks.py)
    const collapsedPairs: Array<[number, number]> = [];
    const collapsedSet = new Set<number>();
    for (let i = 0; i < lms.length; i++) {
      for (let j = i + 1; j < lms.length; j++) {
        const a = lms[i];
        const b = lms[j];
        if (
          Number.isFinite(a.x_norm) && Number.isFinite(a.y_norm) &&
          Number.isFinite(b.x_norm) && Number.isFinite(b.y_norm)
        ) {
          const dist = Math.hypot(a.x_norm - b.x_norm, a.y_norm - b.y_norm);
          if (dist < 0.012) {
            collapsedPairs.push([a.node_id, b.node_id]);
            collapsedSet.add(a.node_id);
            collapsedSet.add(b.node_id);
          }
        }
      }
    }
    const missingCount = Math.max(0, 13 - lms.length);
    const anyRequiredFail =
      qc.status === "fail" ||
      oobIds.size > 0 ||
      nonFiniteIds.size > 0 ||
      collapsedPairs.length > 0 ||
      missingCount > 0;

    return {
      state: anyRequiredFail ? ("FAIL" as const) : (qc.status === "pass" ? ("PASS" as const) : ("FAIL" as const)),
      reason: anyRequiredFail
        ? "One or more landmark QC checks failed."
        : (qc.status === "pass" ? "All required landmark QC checks passed." : `QC reported status: ${qc.status}`),
      oobNodes: Array.from(oobIds).sort((a, b) => a - b).map((id) => ({ idx: id, name: nodeLabel(id) })),
      nonFiniteNodes: Array.from(nonFiniteIds).sort((a, b) => a - b).map((id) => ({ idx: id, name: nodeLabel(id) })),
      collapsedPairs,
      collapsedPairLabels: collapsedPairs.map(([a, b]) => `(${nodeLabel(a)} ↔ ${nodeLabel(b)})`),
      missingCount,
      oobSet: oobIds,
      collapsedSet,
      issues,
    };
  }, [predMatchesSelection, predResult]);

  const predDistChart = useMemo(() => {
    const dist = predResult?.prediction?.probability_distribution;
    if (!dist || !dist.length) return [];
    return dist.map((p, idx) => ({ month: idx + 1, prob: Number((p * 100).toFixed(3)) }));
  }, [predResult]);

  const handleJumpXai = (sid: string, sex: "male" | "female", tab: "landmarks" | "graph" | "analyze") => {
    setXaiSampleId(sid);
    setSelectedDatasetId(sid);
    setPatientSex(sex);
    if (tab === "analyze") {
      setInputMode("dataset");
      setOverlayView("square");
      predReqSeqRef.current += 1;
      setPredResult(null);
      setPredCkptPath(null);
      setPredError(null);
    }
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
            </div>

            <div className="flex items-center gap-2.5">
              {/* Persistent Run Selector */}
              <select
                value={activeRunId}
                onChange={(e) => { setUserPickedRun(true); setActiveRunId(e.target.value); }}
                title="Active Experiment Run"
                className="px-2.5 py-1.5 rounded-xl border border-[#e2e8f0] dark:border-slate-700 bg-[#f8fafc] dark:bg-slate-800 text-xs font-bold max-w-[165px]"
              >
                {selectableRuns.length > 0 ? selectableRuns.map((e: any) => (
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
                  </div>
                  <div className="flex gap-2">
                    <button type="button" onClick={() => setActiveTab("analyze")} className="px-4 py-2 bg-[#6378ec] hover:bg-[#5267dc] text-white text-xs font-bold rounded-xl flex items-center gap-1.5">
                      Predict Bone Age <ArrowRight className="w-3.5 h-3.5" />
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
                    {runHistory.length > 0 ? (
                      <>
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
                      </>
                    ) : (
                      <>
                        <h3 className="text-sm font-bold">Subgroup MAE & RMSE ({activeRunId}, {evalSplit.toUpperCase()})</h3>
                        <div className="text-[10px] text-[#8c98ad] mb-2">Ensemble blend (no single epoch curve) — switch dropdown to <span className="font-mono">osga_full</span> for loss curves.</div>
                        <div className="h-56">
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={subgroupChartData}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                              <XAxis dataKey="name" tick={{ fontSize: 9 }} />
                              <YAxis tick={{ fontSize: 10 }} />
                              <Tooltip />
                              <Legend wrapperStyle={{ fontSize: 11 }} />
                              <Bar dataKey="MAE" name="MAE (months)" fill="#4f46e5" radius={[4, 4, 0, 0]} />
                              <Bar dataKey="RMSE" name="RMSE (months)" fill="#f97316" radius={[4, 4, 0, 0]} />
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      </>
                    )}
                  </div>

                  <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
                    {runHistory.length > 0 ? (
                      <>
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
                      </>
                    ) : (
                      <>
                        <h3 className="text-sm font-bold">Clinical Tolerance ±6m / ±12m ({activeRunId}, {evalSplit.toUpperCase()})</h3>
                        <div className="text-[10px] text-[#8c98ad] mb-2">Share of predictions within ±6 and ±12 months per subgroup (real evaluated data).</div>
                        <div className="h-56">
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={subgroupChartData}>
                              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                              <XAxis dataKey="name" tick={{ fontSize: 9 }} />
                              <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 10 }} />
                              <Tooltip />
                              <Legend wrapperStyle={{ fontSize: 11 }} />
                              <Bar dataKey="Acc6" name="Within ±6m (%)" fill="#2563eb" radius={[4, 4, 0, 0]} />
                              <Bar dataKey="Acc12" name="Within ±12m (%)" fill="#10b981" radius={[4, 4, 0, 0]} />
                            </BarChart>
                          </ResponsiveContainer>
                        </div>
                      </>
                    )}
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

            {/* 3, 4, 5. TRAINING & MONITOR */}
            {activeTab === "stage1" && <TrainingPanels mode="stage1" activeRunId={singleCkptRunId} />}
            {activeTab === "stage2" && <TrainingPanels mode="stage2" activeRunId={singleCkptRunId} />}
            {activeTab === "monitor" && <TrainingPanels mode="monitor" activeRunId={singleCkptRunId} />}

            {/* 6, 7. LANDMARKS & GRAPH ATTENTION */}
            {activeTab === "landmarks" && (
              <InterpretabilityPanels
                mode="landmarks"
                activeRunId={singleCkptRunId}
                initialSampleId={xaiSampleId}
              />
            )}
            {activeTab === "graph" && (
              <InterpretabilityPanels
                mode="graph"
                activeRunId={singleCkptRunId}
                initialSampleId={xaiSampleId}
              />
            )}

            {/* 9. BONE AGE PREDICTION */}
            {activeTab === "analyze" && (
              <div className="space-y-6">
                <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                  <div>
                    <div className="text-xs font-bold text-[#7e8a9f] uppercase tracking-wider">OSGA-Net / Real Model Inference</div>
                    <h1 className="text-2xl font-extrabold text-[#1a253c] dark:text-white mt-1">Interactive Bone Age Prediction</h1>
                  </div>
                  <div className="flex rounded-xl border border-[#e2e8f0] dark:border-slate-700 p-1 bg-white dark:bg-slate-900 text-xs">
                    <button
                      type="button"
                      onClick={() => {
                        setInputMode("upload");
                        setOverlayView("original");
                        predReqSeqRef.current += 1;
                        setPredResult(null);
                        setPredCkptPath(null);
                        setPredError(null);
                      }}
                      className={`px-3 py-1 rounded-lg font-bold ${inputMode === "upload" ? "bg-[#6378ec] text-white" : "text-[#78859b]"}`}
                    >
                      Upload X-ray
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setInputMode("dataset");
                        setOverlayView("square");
                        predReqSeqRef.current += 1;
                        setPredResult(null);
                        setPredCkptPath(null);
                        setPredError(null);
                      }}
                      className={`px-3 py-1 rounded-lg font-bold ${inputMode === "dataset" ? "bg-[#6378ec] text-white" : "text-[#78859b]"}`}
                    >
                      RSNA Test Sample
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  <div className="lg:col-span-5 space-y-4">
                    <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 space-y-4">
                      {inputMode === "upload" ? (
                        <div className="space-y-2.5">
                          <input ref={fileInputRef} type="file" accept="image/png,image/jpeg" onChange={handleFileChange} className="hidden" />
                          {previewUrl ? (
                            <>
                              <div className="flex items-center justify-between text-[11px]">
                                <div className="flex rounded-lg border border-[#e2e8f0] dark:border-slate-700 p-0.5 bg-[#f8fafc] dark:bg-slate-800">
                                  <button type="button" onClick={() => setOverlayView("original")} className={`px-2 py-0.5 rounded font-bold ${overlayView === "original" ? "bg-[#6378ec] text-white" : "text-[#78859b]"}`}>Original Aspect</button>
                                  <button type="button" onClick={() => setOverlayView("square")} className={`px-2 py-0.5 rounded font-bold ${overlayView === "square" ? "bg-[#6378ec] text-white" : "text-[#78859b]"}`}>Square Padded</button>
                                </div>
                                <button type="button" onClick={() => fileInputRef.current?.click()} className="text-[#6378ec] font-bold hover:underline">Change Image</button>
                              </div>
                              {(() => {
                                const ow = predMatchesSelection && predResult?.input?.width ? predResult.input.width : (uploadDims?.w || 0);
                                const oh = predMatchesSelection && predResult?.input?.height ? predResult.input.height : (uploadDims?.h || 0);
                                const tm = predMatchesSelection ? predResult?.transform_meta : null;
                                const canRenderOrig = ow > 0 && oh > 0;
                                const sqSize = predMatchesSelection && predResult?.model?.img_size ? predResult.model.img_size : activeCkptOption.imgSize;
                                const showOrigMode = overlayView === "original" || !tm;
                                return (
                                  <div className="bg-black rounded-xl h-72 p-4 flex items-center justify-center relative overflow-hidden">
                                    {showOrigMode && canRenderOrig ? (
                                      <div
                                        className="relative max-w-full max-h-full border border-slate-700/80"
                                        style={{ aspectRatio: `${ow} / ${oh}`, height: oh >= ow ? "100%" : "auto", width: ow > oh ? "100%" : "auto" }}
                                      >
                                        <img src={previewUrl} alt="Upload" className="w-full h-full object-fill block" />
                                        {showOverlay && predMatchesSelection && predResult?.landmarks && (
                                          <svg viewBox={`0 0 ${ow} ${oh}`} className="absolute inset-0 w-full h-full pointer-events-none overflow-visible">
                                            {predResult.landmarks.map((lm) => {
                                              const isBad = tab8Qc?.oobSet.has(lm.node_id) || tab8Qc?.collapsedSet.has(lm.node_id);
                                              const unit = Math.max(ow, oh);
                                              return (
                                                <g key={lm.node_id}>
                                                  {isBad && (
                                                    <circle cx={lm.x_orig_px} cy={lm.y_orig_px} r={unit * 0.025} fill="none" stroke="#ef4444" strokeWidth={unit * 0.004} strokeDasharray={`${unit * 0.008},${unit * 0.005}`} />
                                                  )}
                                                  <circle cx={lm.x_orig_px} cy={lm.y_orig_px} r={unit * 0.015} fill={lm.color || "#f97316"} stroke="#fff" strokeWidth={unit * 0.003} />
                                                  <text x={lm.x_orig_px + unit * 0.019} y={lm.y_orig_px + unit * 0.009} fill="#fef08a" fontSize={unit * 0.026} fontWeight="bold">{lm.display_index ?? lm.node_id}</text>
                                                </g>
                                              );
                                            })}
                                          </svg>
                                        )}
                                      </div>
                                    ) : tm ? (
                                      <div className="relative h-full max-w-full aspect-square border border-slate-700/80 bg-[#0b0f19]" title={`Square padded ${sqSize}×${sqSize} coordinate frame`}>
                                        <img
                                          src={previewUrl}
                                          alt="Upload (padded square)"
                                          className="absolute object-fill block"
                                          style={{
                                            left: `${(tm.pad_x / Math.max(1, tm.side)) * 100}%`,
                                            top: `${(tm.pad_y / Math.max(1, tm.side)) * 100}%`,
                                            width: `${(tm.rot_w / Math.max(1, tm.side)) * 100}%`,
                                            height: `${(tm.rot_h / Math.max(1, tm.side)) * 100}%`,
                                          }}
                                        />
                                        {showOverlay && predMatchesSelection && predResult?.landmarks && (
                                          <svg viewBox="0 0 100 100" className="absolute inset-0 w-full h-full pointer-events-none overflow-visible">
                                            {predResult.landmarks.map((lm) => {
                                              const isBad = tab8Qc?.oobSet.has(lm.node_id) || tab8Qc?.collapsedSet.has(lm.node_id);
                                              return (
                                                <g key={lm.node_id}>
                                                  {isBad && (
                                                    <circle cx={lm.x_norm * 100} cy={lm.y_norm * 100} r={3.0} fill="none" stroke="#ef4444" strokeWidth={0.55} strokeDasharray="1.1,0.7" />
                                                  )}
                                                  <circle cx={lm.x_norm * 100} cy={lm.y_norm * 100} r={1.8} fill={lm.color || "#f97316"} stroke="#fff" strokeWidth={0.45} />
                                                  <text x={lm.x_norm * 100 + 2.2} y={lm.y_norm * 100 + 1.0} fill="#fef08a" fontSize="3.0" fontWeight="bold">{lm.display_index ?? lm.node_id}</text>
                                                </g>
                                              );
                                            })}
                                          </svg>
                                        )}
                                      </div>
                                    ) : (
                                      <img src={previewUrl} alt="Upload" className="max-h-full max-w-full object-contain" />
                                    )}
                                  </div>
                                );
                              })()}
                            </>
                          ) : (
                            <div
                              onClick={() => fileInputRef.current?.click()}
                              className="border-2 border-dashed border-[#cbd5e1] dark:border-slate-700 rounded-2xl h-64 flex flex-col items-center justify-center cursor-pointer overflow-hidden bg-[#f8fafc] dark:bg-slate-950"
                            >
                              <Upload className="w-8 h-8 text-[#6378ec] mb-2" />
                              <div className="text-xs font-bold">Click to upload hand X-ray (PNG/JPEG)</div>
                            </div>
                          )}
                        </div>
                      ) : (
                        <div className="space-y-3">
                          <select
                            value={activeDatasetSampleId}
                            onChange={(e) => {
                              const nextId = e.target.value;
                              setSelectedDatasetId(nextId);
                              const match = (testSampleList?.samples || []).find((s: any) => s.id === nextId);
                              if (match?.sex === "male" || match?.sex === "female") {
                                setPatientSex(match.sex);
                              }
                              predReqSeqRef.current += 1;
                              setPredResult(null);
                              setPredCkptPath(null);
                              setPredError(null);
                            }}
                            className="w-full px-3 py-2 rounded-xl border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-800 text-xs"
                          >
                            {(testSampleList?.samples || []).map((s: any) => (
                              <option key={s.id} value={s.id}>Test ID #{s.id} ({s.sex}, Ref {s.boneage_months}m)</option>
                            ))}
                          </select>
                          {activeDatasetSampleId && (
                            <>
                              <div className="flex items-center justify-between text-[11px]">
                                <div className="flex rounded-lg border border-[#e2e8f0] dark:border-slate-700 p-0.5 bg-[#f8fafc] dark:bg-slate-800">
                                  <button type="button" onClick={() => setOverlayView("square")} className={`px-2 py-0.5 rounded font-bold ${overlayView === "square" ? "bg-[#6378ec] text-white" : "text-[#78859b]"}`}>Square Model Input</button>
                                  <button type="button" onClick={() => setOverlayView("original")} className={`px-2 py-0.5 rounded font-bold ${overlayView === "original" ? "bg-[#6378ec] text-white" : "text-[#78859b]"}`}>Original Aspect Ratio</button>
                                </div>
                                <span className="font-mono text-[#78859b]">
                                  {overlayView === "square"
                                    ? `${predMatchesSelection && predResult?.model?.img_size ? predResult.model.img_size : activeCkptOption.imgSize}×${predMatchesSelection && predResult?.model?.img_size ? predResult.model.img_size : activeCkptOption.imgSize} CLAHE`
                                    : (activeDatasetSampleObj?.width ? `${activeDatasetSampleObj.width}×${activeDatasetSampleObj.height}px` : "raw")}
                                </span>
                              </div>
                              {(() => {
                                const sqSize = predMatchesSelection && predResult?.model?.img_size ? predResult.model.img_size : activeCkptOption.imgSize;
                                const ow = (predMatchesSelection && predResult?.input?.width) || activeDatasetSampleObj?.width || 0;
                                const oh = (predMatchesSelection && predResult?.input?.height) || activeDatasetSampleObj?.height || 0;
                                return (
                                  <div className="bg-black rounded-xl h-72 p-4 flex items-center justify-center relative overflow-hidden">
                                    {overlayView === "square" || ow <= 0 || oh <= 0 ? (
                                      <div className="relative h-full max-w-full aspect-square border border-slate-700/80">
                                        <img
                                          src={datasetImageUrl(activeDatasetSampleId, "clahe", sqSize)}
                                          alt={`Sample ${activeDatasetSampleId} CLAHE`}
                                          className="w-full h-full object-fill block"
                                        />
                                        {showOverlay && predMatchesSelection && predResult?.landmarks && (
                                          <svg viewBox="0 0 100 100" className="absolute inset-0 w-full h-full pointer-events-none overflow-visible">
                                            {predResult.landmarks.map((lm) => {
                                              const isBad = tab8Qc?.oobSet.has(lm.node_id) || tab8Qc?.collapsedSet.has(lm.node_id);
                                              return (
                                                <g key={lm.node_id}>
                                                  {isBad && (
                                                    <circle cx={lm.x_norm * 100} cy={lm.y_norm * 100} r={3.0} fill="none" stroke="#ef4444" strokeWidth={0.55} strokeDasharray="1.1,0.7" />
                                                  )}
                                                  <circle cx={lm.x_norm * 100} cy={lm.y_norm * 100} r={1.8} fill={lm.color || "#f97316"} stroke="#fff" strokeWidth={0.45} />
                                                  <text x={lm.x_norm * 100 + 2.2} y={lm.y_norm * 100 + 1.0} fill="#fef08a" fontSize="3.0" fontWeight="bold">{lm.display_index ?? lm.node_id}</text>
                                                </g>
                                              );
                                            })}
                                          </svg>
                                        )}
                                      </div>
                                    ) : (
                                      <div
                                        className="relative max-w-full max-h-full border border-slate-700/80"
                                        style={{ aspectRatio: `${ow} / ${oh}`, height: oh >= ow ? "100%" : "auto", width: ow > oh ? "100%" : "auto" }}
                                      >
                                        <img
                                          src={datasetImageUrl(activeDatasetSampleId, "raw", sqSize)}
                                          alt={`Sample ${activeDatasetSampleId} original`}
                                          className="w-full h-full object-fill block"
                                        />
                                        {showOverlay && predMatchesSelection && predResult?.landmarks && (
                                          <svg viewBox={`0 0 ${ow} ${oh}`} className="absolute inset-0 w-full h-full pointer-events-none overflow-visible">
                                            {predResult.landmarks.map((lm) => {
                                              const isBad = tab8Qc?.oobSet.has(lm.node_id) || tab8Qc?.collapsedSet.has(lm.node_id);
                                              const unit = Math.max(ow, oh);
                                              return (
                                                <g key={lm.node_id}>
                                                  {isBad && (
                                                    <circle cx={lm.x_orig_px} cy={lm.y_orig_px} r={unit * 0.025} fill="none" stroke="#ef4444" strokeWidth={unit * 0.004} strokeDasharray={`${unit * 0.008},${unit * 0.005}`} />
                                                  )}
                                                  <circle cx={lm.x_orig_px} cy={lm.y_orig_px} r={unit * 0.015} fill={lm.color || "#f97316"} stroke="#fff" strokeWidth={unit * 0.003} />
                                                  <text x={lm.x_orig_px + unit * 0.019} y={lm.y_orig_px + unit * 0.009} fill="#fef08a" fontSize={unit * 0.026} fontWeight="bold">{lm.display_index ?? lm.node_id}</text>
                                                </g>
                                              );
                                            })}
                                          </svg>
                                        )}
                                      </div>
                                    )}
                                  </div>
                                );
                              })()}
                            </>
                          )}
                        </div>
                      )}

                      <div className="space-y-3 text-xs">
                        <div className="flex items-center justify-between">
                          <span className="font-bold text-[#55637e] dark:text-slate-300">Checkpoint</span>
                          <label className="flex items-center gap-1.5 cursor-pointer"><input type="checkbox" checked={showOverlay} onChange={(e) => setShowOverlay(e.target.checked)} /> Overlay 13 Landmarks</label>
                        </div>
                        <select value={selectedCkptPath} onChange={(e) => handleCheckpointChange(e.target.value)} className="w-full px-3 py-2 rounded-xl border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-800">
                          {tab8Checkpoints.map((c) => (
                            <option key={c.path} value={c.path}>
                              {c.label}{c.valMae !== null ? ` (val ${Number(c.valMae).toFixed(2)}m)` : ""}{c.exists === false ? " [MISSING]" : ""}{c.compatible === false ? " [INCOMPATIBLE]" : ""}
                            </option>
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

                    {predMatchesSelection && predResult ? (
                      <>
                        {/* Checkpoint Attribution & Landmark Quality-Control Banner */}
                        <div className={`rounded-2xl p-4 border text-xs space-y-2 ${
                          tab8Qc?.state === "PASS"
                            ? "bg-emerald-50 dark:bg-emerald-950/30 border-emerald-200 dark:border-emerald-800 text-emerald-900 dark:text-emerald-200"
                            : tab8Qc?.state === "FAIL"
                              ? "bg-rose-50 dark:bg-rose-950/30 border-rose-200 dark:border-rose-800 text-rose-900 dark:text-rose-200"
                              : "bg-amber-50 dark:bg-amber-950/30 border-amber-200 dark:border-amber-800 text-amber-900 dark:text-amber-200"
                        }`}>
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2 font-bold">
                              <span className={`px-2.5 py-0.5 rounded-full text-[10px] font-extrabold tracking-wide uppercase ${
                                tab8Qc?.state === "PASS"
                                  ? "bg-emerald-600 text-white"
                                  : tab8Qc?.state === "FAIL"
                                    ? "bg-rose-600 text-white"
                                    : "bg-amber-600 text-white"
                              }`}>
                                {tab8Qc?.state === "PASS" ? "QC PASS" : tab8Qc?.state === "FAIL" ? "QC FAIL" : "QC NOT AVAILABLE"}
                              </span>
                              <span>{activeCkptOption.label}</span>
                            </div>
                            <span className="font-mono text-[10px] opacity-85">
                              {predResult.model.checkpoint_path || predCkptPath || predResult.model.checkpoint_id} · {predResult.model.img_size}px · {predResult.landmark_scheme || predResult.graph?.landmark_scheme || activeCkptOption.scheme}
                            </span>
                          </div>
                          {tab8Qc?.state === "NOT_AVAILABLE" && (
                            <div className="text-[11px]">{tab8Qc.reason}</div>
                          )}
                          {tab8Qc?.state === "PASS" && (
                            <div className="text-[11px]">All required landmark QC checks passed (0 out-of-bounds, 0 non-finite, 0 collapsed pairs, 13/13 nodes present). Note: geometric QC does not replace independent expert anatomical ground-truth accuracy.</div>
                          )}
                          {tab8Qc?.state === "FAIL" && (
                            <div className="space-y-1 text-[11px]">
                              <div className="flex flex-wrap gap-3 font-bold">
                                <span>Out-of-bounds: {tab8Qc.oobNodes.length}</span>
                                <span>Collapsed pairs (&lt;1.2%): {tab8Qc.collapsedPairs.length}</span>
                                <span>Non-finite: {tab8Qc.nonFiniteNodes.length}</span>
                                {tab8Qc.missingCount > 0 && <span>Missing: {tab8Qc.missingCount}</span>}
                              </div>
                              {tab8Qc.oobNodes.length > 0 && (
                                <div className="break-words"><span className="font-bold">OOB nodes:</span> {tab8Qc.oobNodes.map((n) => n.name).join(", ")}</div>
                              )}
                              {tab8Qc.collapsedPairLabels && tab8Qc.collapsedPairLabels.length > 0 && (
                                <div className="break-words"><span className="font-bold">Collapsed pairs:</span> {tab8Qc.collapsedPairLabels.join("; ")}</div>
                              )}
                              {tab8Qc.nonFiniteNodes.length > 0 && (
                                <div className="break-words"><span className="font-bold">Non-finite nodes:</span> {tab8Qc.nonFiniteNodes.map((n) => n.name).join(", ")}</div>
                              )}
                              {tab8Qc.issues.filter((iss) => !["out_of_image_bounds", "collapsed_or_duplicate_landmarks", "invalid_non_finite"].includes(iss.code)).map((iss, idx) => (
                                <div key={idx} className="opacity-90">• <span className="font-semibold">{iss.code}:</span> {iss.message}</div>
                              ))}
                            </div>
                          )}
                        </div>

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
                            <div className="text-[10px] font-bold uppercase text-[#8c98ad]">90% / 95% Intervals</div>
                            <div className="text-lg font-extrabold font-mono mt-1">{predResult.uncertainty.central_95_mass_interval_months[0].toFixed(0)}–{predResult.uncertainty.central_95_mass_interval_months[1].toFixed(0)}m</div>
                            <div className="text-[11px] text-[#78859b]">
                              {predResult.uncertainty.central_90_mass_interval_months
                                ? `90%: ${predResult.uncertainty.central_90_mass_interval_months[0].toFixed(0)}–${predResult.uncertainty.central_90_mass_interval_months[1].toFixed(0)}m · `
                                : ""}
                              Peak: {predResult.prediction.most_probable_age_months}m
                            </div>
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
                            <div className="text-[11px] text-[#78859b] truncate">{predResult.model.checkpoint_id} · {predResult.timing_ms?.toFixed(0)}ms</div>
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
                          {(predResult.landmarks || []).map((lm) => {
                            const isOob = tab8Qc?.oobSet.has(lm.node_id);
                            const isCol = tab8Qc?.collapsedSet.has(lm.node_id);
                            return (
                              <div key={lm.node_id} className={`p-2 rounded-lg flex items-center justify-between gap-1 border ${isOob || isCol ? "bg-rose-50 dark:bg-rose-950/30 border-rose-200 dark:border-rose-800" : "bg-[#f7f9fd] dark:bg-slate-800 border-transparent"}`}>
                                <span className="font-bold truncate flex items-center gap-1">
                                  <span className="w-2 h-2 rounded-full flex-shrink-0" style={{ backgroundColor: lm.color || "#f97316" }} />
                                  <span className="truncate">
                                    {lm.display_index != null ? `${lm.display_index}. ` : ""}
                                    {lm.display_name || ARCH_NODE_NAMES[lm.node_id] || lm.name}
                                  </span>
                                </span>
                                <span className="flex items-center gap-1 flex-shrink-0 font-mono">
                                  {isOob && <span className="px-1 rounded bg-rose-600 text-white text-[9px] font-bold">OOB</span>}
                                  {isCol && <span className="px-1 rounded bg-amber-600 text-white text-[9px] font-bold">COL</span>}
                                  <span className="text-[#6378ec]">wt {((predResult.readout_weights?.[lm.name] || 0) * 100).toFixed(1)}%</span>
                                </span>
                              </div>
                            );
                          })}
                        </div>
                      </>
                    ) : (
                      <div className="bg-white dark:bg-slate-900 rounded-2xl p-12 border border-[#e9edf5] dark:border-slate-800 text-center text-xs text-[#8c98ad]">
                        {predicting
                          ? `Running ${activeCkptOption.label} (${activeCkptOption.path})...`
                          : "Select or upload a radiograph and click Predict Bone Age (or change the Checkpoint dropdown) to run real inference, 13-landmark overlay, and QC."}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* 9..12 EVALUATION, ABLATIONS, SUBGROUPS, UNCERTAINTY */}
            {(activeTab === "evaluation" || activeTab === "ablations" || activeTab === "subgroups" || activeTab === "uncertainty") && (
              <AnalyticsPanels mode={activeTab} activeRunId={activeRunId} split={evalSplit} onSplitChange={setEvalSplit} />
            )}
          </main>
        </div>
      </div>
    </div>
  );
};
