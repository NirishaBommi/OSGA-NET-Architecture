import React, { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  BarChart, Bar, ScatterChart, Scatter, LineChart, Line, XAxis, YAxis,
  CartesianGrid, Tooltip, Legend, ResponsiveContainer, ReferenceLine,
} from "recharts";
import { AlertTriangle, CheckCircle2, Download, Play, Search } from "lucide-react";
import {
  fetchEvaluation, fetchEvaluationPredictions, runEvaluationNow, fetchAblations,
  fetchSubgroupAnalysis, fetchUncertaintyCalibration, fetchBaselinesComparison,
  runPairedBootstrap, fetchExperiments,
} from "../../services/api";

interface Props {
  mode: "evaluation" | "ablations" | "subgroups" | "uncertainty" | "baselines";
  activeRunId: string;
  split: "val" | "test";
  onSplitChange: (s: "val" | "test") => void;
}

export const AnalyticsPanels: React.FC<Props> = ({ mode, activeRunId, split, onSplitChange }) => {
  const [predSearch, setPredSearch] = useState("");
  const [evaluating, setEvaluating] = useState(false);
  const [bootA, setBootA] = useState(activeRunId);
  const [bootB, setBootB] = useState("base_effnet_concat");
  const [nResamples, setNResamples] = useState(1000);
  const [bootResult, setBootResult] = useState<any | null>(null);
  const [bootLoading, setBootLoading] = useState(false);

  const { data: evalData, refetch: refetchEval } = useQuery({
    queryKey: ["evaluation", split, activeRunId],
    queryFn: () => fetchEvaluation(split, activeRunId),
    enabled: mode === "evaluation",
  });

  const { data: predsResp, refetch: refetchPreds } = useQuery({
    queryKey: ["evalPredictions", split, activeRunId],
    queryFn: () => fetchEvaluationPredictions(split, activeRunId),
    enabled: mode === "evaluation",
  });

  const { data: abData } = useQuery({
    queryKey: ["ablations", split],
    queryFn: () => fetchAblations(split),
    enabled: mode === "ablations",
  });

  const { data: subData } = useQuery({
    queryKey: ["subgroups", split, activeRunId],
    queryFn: () => fetchSubgroupAnalysis(split, activeRunId),
    enabled: mode === "subgroups",
  });

  const { data: uncData } = useQuery({
    queryKey: ["uncertaintyCal", split, activeRunId],
    queryFn: () => fetchUncertaintyCalibration(split, activeRunId),
    enabled: mode === "uncertainty",
  });

  const { data: baseData } = useQuery({
    queryKey: ["baselinesComp", split],
    queryFn: () => fetchBaselinesComparison(split),
    enabled: mode === "baselines",
  });

  const { data: expData } = useQuery({
    queryKey: ["experiments"],
    queryFn: fetchExperiments,
    enabled: mode === "baselines",
  });

  const preds = predsResp?.predictions || [];
  const filteredPreds = useMemo(() => {
    const q = predSearch.trim().toLowerCase();
    const list = q ? preds.filter((p: any) => String(p.id).toLowerCase().includes(q)) : preds;
    return list.slice(0, 120);
  }, [preds, predSearch]);

  const errorHist = useMemo(() => {
    if (!preds.length) return [];
    const bins: Record<string, number> = {};
    for (let b = -30; b <= 30; b += 4) bins[`${b}`] = 0;
    for (const p of preds) {
      const clamped = Math.max(-30, Math.min(29, Number(p.residual)));
      const bucket = Math.floor(clamped / 4) * 4;
      const k = String(bucket);
      if (k in bins) bins[k] += 1;
    }
    return Object.entries(bins).map(([k, count]) => ({ bin: `${k}m`, count }));
  }, [preds]);

  const handleRunEval = async () => {
    setEvaluating(true);
    try {
      await runEvaluationNow(activeRunId, split);
      await refetchEval();
      await refetchPreds();
    } catch (e: any) {
      alert(e.message || "Evaluation failed");
    } finally {
      setEvaluating(false);
    }
  };

  const downloadPredictionsCsv = () => {
    if (!preds.length) return;
    const headers = ["id", "true_age", "pred_age", "abs_error", "residual", "std", "variance", "male", "chron_months"];
    const lines = [headers.join(","), ...preds.map((r: any) => headers.map((h) => r[h] ?? "").join(","))];
    const blob = new Blob([lines.join("\n")], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${activeRunId}_preds_${split}.csv`;
    a.click();
  };

  const handleBootstrap = async () => {
    setBootLoading(true);
    try {
      const r = await runPairedBootstrap({ run_a: bootA, run_b: bootB, split, n_resamples: nResamples, seed: 0 });
      setBootResult(r);
    } catch (e: any) {
      alert(e.message || "Bootstrap failed");
    } finally {
      setBootLoading(false);
    }
  };

  const splitBadge = (
    <div className="flex items-center gap-2 text-xs">
      <div className="flex rounded-xl border border-[#e2e8f0] dark:border-slate-700 p-0.5 bg-white dark:bg-slate-900">
        {(["val", "test"] as const).map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => onSplitChange(s)}
            className={`px-3 py-1 rounded-lg font-bold capitalize ${split === s ? "bg-[#6378ec] text-white" : "text-[#78859b]"}`}
          >
            {s === "val" ? "Validation" : "Held-Out Test"}
          </button>
        ))}
      </div>
    </div>
  );

  // 1. MODEL EVALUATION
  if (mode === "evaluation") {
    const ov = evalData?.overall;
    return (
      <div className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <div className="text-xs font-bold text-[#7e8a9f] uppercase tracking-wider">OSGA-Net / Evaluation · {activeRunId}</div>
            <h1 className="text-2xl font-extrabold text-[#1a253c] dark:text-slate-100 mt-1">Model Evaluation & Residuals</h1>
            <p className="text-xs text-[#8c98ad] mt-1">{evalData?.split_protocol || "development split"} · Evaluated strictly without test-set model selection.</p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {splitBadge}
            <button type="button" onClick={handleRunEval} disabled={evaluating} className="px-3.5 py-2 rounded-xl bg-[#142042] text-white text-xs font-bold flex items-center gap-1.5 disabled:opacity-50">
              <Play className="w-3.5 h-3.5" /> {evaluating ? "Evaluating..." : "Re-Run Eval"}
            </button>
            <button type="button" onClick={downloadPredictionsCsv} disabled={!preds.length} className="px-3.5 py-2 rounded-xl border border-[#e2e8f0] dark:border-slate-700 text-xs font-bold flex items-center gap-1.5 disabled:opacity-40">
              <Download className="w-3.5 h-3.5" /> CSV
            </button>
          </div>
        </div>

        {!ov ? (
          <div className="bg-white dark:bg-slate-900 rounded-2xl p-10 text-center text-xs text-[#8c98ad] border border-[#e9edf5] dark:border-slate-800">
            Pending — run <code className="font-mono">evaluate.py --ckpt runs/{activeRunId}/best.pt --splits data/splits.csv --split {split}</code>.
          </div>
        ) : (
          <>
            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3">
              {[
                { lbl: "MAE", val: `${ov.mae.toFixed(2)}m` },
                { lbl: "RMSE", val: `${ov.rmse.toFixed(2)}m` },
                { lbl: "Within ±6m", val: `${ov.acc_6mo.toFixed(1)}%` },
                { lbl: "Within ±12m", val: `${ov.acc_12mo.toFixed(1)}%` },
                { lbl: "Pearson r", val: ov.pearson_r !== null && ov.pearson_r !== undefined ? ov.pearson_r.toFixed(3) : "—" },
                { lbl: "Mean Error", val: ov.mean_error !== undefined ? `${ov.mean_error >= 0 ? "+" : ""}${ov.mean_error.toFixed(2)}m` : "—" },
                { lbl: "Median AE", val: ov.median_ae !== undefined ? `${ov.median_ae.toFixed(2)}m` : "—" },
                { lbl: "Error SD", val: ov.error_sd !== undefined ? `${ov.error_sd.toFixed(2)}m` : "—" },
              ].map((c) => (
                <div key={c.lbl} className="bg-white dark:bg-slate-900 rounded-2xl p-3.5 border border-[#e9edf5] dark:border-slate-800">
                  <div className="text-[10px] font-bold text-[#8c98ad] uppercase">{c.lbl}</div>
                  <div className="text-lg font-extrabold text-[#1a253c] dark:text-slate-100 mt-0.5 font-mono">{c.val}</div>
                </div>
              ))}
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
                <h3 className="text-sm font-bold mb-2">Actual vs Predicted Bone Age ({preds.length} cases)</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                      <XAxis type="number" dataKey="true_age" name="Actual" unit="m" domain={[0, 235]} tick={{ fontSize: 10 }} />
                      <YAxis type="number" dataKey="pred_age" name="Predicted" unit="m" domain={[0, 235]} tick={{ fontSize: 10 }} />
                      <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                      <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 230, y: 230 }]} stroke="#ef4444" strokeDasharray="4 4" />
                      <Scatter name="Radiographs" data={preds.slice(0, 400)} fill="#4f46e5" fillOpacity={0.55} />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
                <h3 className="text-sm font-bold mb-2">Signed Residual Histogram (pred − true)</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={errorHist}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                      <XAxis dataKey="bin" tick={{ fontSize: 9 }} />
                      <YAxis tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <Bar dataKey="count" name="Cases" fill="#0ea5e9" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
                <h3 className="text-sm font-bold mb-2">Residuals vs Predicted Age</h3>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                      <XAxis type="number" dataKey="pred_age" name="Predicted" unit="m" domain={[0, 235]} tick={{ fontSize: 10 }} />
                      <YAxis type="number" dataKey="residual" name="Residual" unit="m" tick={{ fontSize: 10 }} />
                      <Tooltip />
                      <ReferenceLine y={0} stroke="#ef4444" strokeDasharray="4 4" />
                      <Scatter name="Residual" data={preds.slice(0, 400)} fill="#ec4899" fillOpacity={0.5} />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>

            <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-bold">Prediction Comparison Table ({preds.length} total)</h3>
                <div className="relative text-xs">
                  <Search className="w-3.5 h-3.5 absolute left-2.5 top-2.5 text-[#9aa6bd]" />
                  <input value={predSearch} onChange={(e) => setPredSearch(e.target.value)} placeholder="Search ID..." className="pl-8 pr-3 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-transparent" />
                </div>
              </div>
              <div className="max-h-72 overflow-y-auto">
                <table className="w-full text-xs text-left font-mono">
                  <thead className="text-[10px] uppercase text-[#8c98ad] border-b border-[#e9edf5] dark:border-slate-800 sticky top-0 bg-white dark:bg-slate-900">
                    <tr><th className="py-2">ID</th><th>Sex</th><th>Actual</th><th>Pred</th><th>|Err|</th><th>Signed</th><th>SD (σ)</th><th>90% PI</th></tr>
                  </thead>
                  <tbody className="divide-y divide-[#f1f5f9] dark:divide-slate-800">
                    {filteredPreds.map((r: any) => (
                      <tr key={r.id}>
                        <td className="py-1.5 font-bold">{r.id}</td>
                        <td className="font-sans capitalize">{r.male ? "male" : "female"}</td>
                        <td>{r.true_age}m</td>
                        <td className="text-[#6378ec] font-bold">{r.pred_age}m</td>
                        <td>{r.abs_error}m</td>
                        <td className={r.residual >= 0 ? "text-emerald-600" : "text-rose-500"}>{r.residual >= 0 ? `+${r.residual}` : r.residual}m</td>
                        <td>{r.std}m</td>
                        <td>{r.pi90 ? `[${r.pi90[0]}, ${r.pi90[1]}]` : "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </>
        )}
      </div>
    );
  }

  // 2. ABLATION STUDY
  if (mode === "ablations") {
    const rows = abData?.ablations || [];
    const chartData = rows.filter((r: any) => r.mae !== null).map((r: any) => ({
      name: r.label.replace("Full OSGA-Net", "Full").replace(" (original 512px)", " (512)"),
      MAE: Number(r.mae.toFixed(2)),
      RMSE: Number((r.rmse || 0).toFixed(2)),
    }));
    return (
      <div className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <div className="text-xs font-bold text-[#7e8a9f] uppercase tracking-wider">OSGA-Net / Controlled Component Isolation</div>
            <h1 className="text-2xl font-extrabold text-[#1a253c] dark:text-slate-100 mt-1">Table V Ablation Study</h1>
            <p className="text-xs text-[#8c98ad] mt-1">{abData?.split_protocol || "development split"} · Paired 384×384 budget (`10+30` / `0+40` epochs, `bs=8×4`).</p>
          </div>
          {splitBadge}
        </div>

        <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="text-[10px] uppercase text-[#8c98ad] border-b border-[#e9edf5] dark:border-slate-800">
              <tr>
                <th className="py-2.5 px-2">Configuration</th><th>Status</th><th>MAE (mo.)</th><th>RMSE (mo.)</th><th>±6m (%)</th><th>±12m (%)</th><th>95% CI</th><th>vs Full</th><th>Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#f1f5f9] dark:divide-slate-800 font-mono">
              {rows.map((r: any) => (
                <tr key={r.key}>
                  <td className="py-2.5 px-2 font-sans font-bold">{r.label}</td>
                  <td><span className={`px-2 py-0.5 rounded-full text-[10px] font-sans font-bold ${r.status === "completed" ? "bg-emerald-50 text-emerald-700" : "bg-amber-50 text-amber-700"}`}>{r.status === "completed" ? "Evaluated" : "Pending"}</span></td>
                  <td className="font-bold text-[#6378ec]">{r.mae !== null ? r.mae.toFixed(2) : "—"}</td>
                  <td>{r.rmse !== null ? r.rmse.toFixed(2) : "—"}</td>
                  <td>{r.acc6 !== null ? `${r.acc6.toFixed(1)}%` : "—"}</td>
                  <td>{r.acc12 !== null ? `${r.acc12.toFixed(1)}%` : "—"}</td>
                  <td>{r.ci95 ? `[${r.ci95[0].toFixed(2)}, ${r.ci95[1].toFixed(2)}]` : "—"}</td>
                  <td className={r.pct_change_vs_full > 0 ? "text-rose-500 font-bold" : "text-emerald-600 font-bold"}>
                    {r.pct_change_vs_full !== null ? `${r.pct_change_vs_full > 0 ? "+" : ""}${r.pct_change_vs_full}%` : "—"}
                  </td>
                  <td>{r.duration_sec ? `${(r.duration_sec / 60).toFixed(0)}m` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
            <h3 className="text-sm font-bold mb-3">MAE Comparison (months)</h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                  <YAxis domain={[0, "auto"]} tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Bar dataKey="MAE" fill="#4f46e5" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
            <h3 className="text-sm font-bold mb-3">RMSE Comparison (months)</h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                  <YAxis domain={[0, "auto"]} tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Bar dataKey="RMSE" fill="#f97316" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // 3. SUBGROUP ANALYSIS
  if (mode === "subgroups") {
    const sg = subData?.subgroups || {};
    const order = [
      { key: "male", label: "Male" },
      { key: "female", label: "Female" },
      { key: "younger_female", label: "Younger Female (≤11y)" },
      { key: "older_female", label: "Older Female (>11y)" },
      { key: "younger_male", label: "Younger Male (≤13y)" },
      { key: "older_male", label: "Older Male (>13y)" },
    ];
    const items = order.map((o) => ({ ...o, ...(sg[o.key] || {}) })).filter((x) => x.n > 0);
    return (
      <div className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <div className="text-xs font-bold text-[#7e8a9f] uppercase tracking-wider">OSGA-Net / Demographic Stratification · {activeRunId}</div>
            <h1 className="text-2xl font-extrabold text-[#1a253c] dark:text-slate-100 mt-1">Subgroup Performance Analysis</h1>
            <p className="text-xs text-[#8c98ad] mt-1">Sex & pubertal age boundaries (Female 11y = 132m, Male 13y = 156m) · {subData?.split_protocol}.</p>
          </div>
          {splitBadge}
        </div>

        <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="text-[10px] uppercase text-[#8c98ad] border-b border-[#e9edf5] dark:border-slate-800">
              <tr><th className="py-2.5 px-2">Subgroup</th><th>Samples (n)</th><th>MAE</th><th>RMSE</th><th>Acc ±6m</th><th>Acc ±12m</th><th>Mean Signed Err</th></tr>
            </thead>
            <tbody className="divide-y divide-[#f1f5f9] dark:divide-slate-800 font-mono">
              {items.map((r: any) => (
                <tr key={r.key}>
                  <td className="py-2.5 px-2 font-sans font-bold">{r.label}</td>
                  <td>{r.n}</td>
                  <td className="font-bold text-[#6378ec]">{r.mae?.toFixed(2)}m</td>
                  <td>{r.rmse?.toFixed(2)}m</td>
                  <td>{r.acc_6mo?.toFixed(1)}%</td>
                  <td>{r.acc_12mo?.toFixed(1)}%</td>
                  <td>{r.mean_error !== undefined ? `${r.mean_error >= 0 ? "+" : ""}${r.mean_error.toFixed(2)}m` : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
          <h3 className="text-sm font-bold mb-3">MAE & RMSE by Sex & Pubertal Age Band</h3>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={items.map((x: any) => ({ name: x.label, MAE: Number(x.mae?.toFixed(2)), RMSE: Number(x.rmse?.toFixed(2)) }))}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="MAE" fill="#4f46e5" radius={[4, 4, 0, 0]} />
                <Bar dataKey="RMSE" fill="#93c5fd" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    );
  }

  // 4. UNCERTAINTY CALIBRATION
  if (mode === "uncertainty") {
    const cal = uncData?.calibration || {};
    const ic = uncData?.interval_calibration || {};
    const levels = ic.levels || [];
    const rel = cal.reliability || [];
    return (
      <div className="space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <div className="text-xs font-bold text-[#7e8a9f] uppercase tracking-wider">OSGA-Net / Ordinal Dispersion · {activeRunId}</div>
            <h1 className="text-2xl font-extrabold text-[#1a253c] dark:text-slate-100 mt-1">Uncertainty Calibration & Coverage</h1>
            <p className="text-xs text-[#8c98ad] mt-1">{uncData?.split_protocol} · Central PMF prediction intervals across 50%, 80%, 90%, 95%.</p>
          </div>
          {splitBadge}
        </div>

        <div className={`p-4 rounded-2xl border text-xs flex items-start gap-3 ${ic.is_calibrated ? "bg-emerald-50 border-emerald-200 text-emerald-900" : "bg-amber-50 dark:bg-amber-950/30 border-amber-200 dark:border-amber-800 text-amber-900 dark:text-amber-200"}`}>
          {ic.is_calibrated ? <CheckCircle2 className="w-4 h-4 mt-0.5 text-emerald-600" /> : <AlertTriangle className="w-4 h-4 mt-0.5 text-amber-600" />}
          <div>
            <div className="font-bold">{ic.available ? (ic.is_calibrated ? "Empirical Coverage Within ±5%" : "Intervals Uncalibrated / Miscalibrated") : "Uncertainty Not Available for Scalar Model"}</div>
            <div>{ic.note || "Run evaluation to measure empirical prediction interval coverage."}</div>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
            <div className="text-[10px] font-bold uppercase text-[#8c98ad]">Pearson r (σ vs |Error|)</div>
            <div className="text-2xl font-extrabold font-mono mt-1">{cal.pearson_std_vs_abs_err !== null && cal.pearson_std_vs_abs_err !== undefined ? cal.pearson_std_vs_abs_err.toFixed(3) : "N/A"}</div>
          </div>
          <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
            <div className="text-[10px] font-bold uppercase text-[#8c98ad]">Pearson r (σ² vs |Error|)</div>
            <div className="text-2xl font-extrabold font-mono mt-1">{cal.pearson_var_vs_abs_err !== null && cal.pearson_var_vs_abs_err !== undefined ? cal.pearson_var_vs_abs_err.toFixed(3) : "N/A"}</div>
          </div>
          <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
            <div className="text-[10px] font-bold uppercase text-[#8c98ad]">Mean Calibration Error</div>
            <div className="text-2xl font-extrabold font-mono mt-1">{ic.mean_calibration_error !== null && ic.mean_calibration_error !== undefined ? `${(ic.mean_calibration_error * 100).toFixed(1)}%` : "N/A"}</div>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
            <h3 className="text-sm font-bold mb-3">Reliability Diagram (Predicted SD Bin vs Observed |Error|)</h3>
            <div className="h-64">
              {rel.length ? (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={rel}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                    <XAxis dataKey="mean_std" name="Mean SD" tickFormatter={(v) => `${Number(v).toFixed(1)}m`} tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="mean_abs_err" name="Observed MAE (m)" stroke="#4f46e5" strokeWidth={2.5} dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="mean_std" name="Mean Predicted σ (m)" stroke="#94a3b8" strokeDasharray="4 4" />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <div className="h-full flex items-center justify-center text-xs text-[#8c98ad]">Unavailable for this variant.</div>
              )}
            </div>
          </div>

          <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800">
            <h3 className="text-sm font-bold mb-3">Expected vs Observed Prediction Interval Coverage</h3>
            <div className="h-64">
              {levels.length ? (
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={levels}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                    <XAxis dataKey="expected_pct" unit="%" tick={{ fontSize: 10 }} />
                    <YAxis domain={[0, 100]} unit="%" tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Legend />
                    <Line type="monotone" dataKey="observed_pct" name="Observed Coverage %" stroke="#10b981" strokeWidth={2.5} dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="expected_pct" name="Ideal Coverage %" stroke="#ef4444" strokeDasharray="4 4" />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <div className="h-full flex items-center justify-center text-xs text-[#8c98ad]">Unavailable.</div>
              )}
            </div>
          </div>
        </div>

        {levels.length > 0 && (
          <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 overflow-x-auto">
            <table className="w-full text-xs text-left font-mono">
              <thead className="text-[10px] uppercase text-[#8c98ad] border-b border-[#e9edf5] dark:border-slate-800">
                <tr><th className="py-2">Expected</th><th>Observed</th><th>Abs Gap</th><th>Signed Gap</th><th>Mean Width</th></tr>
              </thead>
              <tbody className="divide-y divide-[#f1f5f9] dark:divide-slate-800">
                {levels.map((l: any) => (
                  <tr key={l.expected_pct}>
                    <td className="py-2 font-bold">{l.expected_pct}%</td>
                    <td>{l.observed_pct}%</td>
                    <td>{(l.calibration_error * 100).toFixed(2)}%</td>
                    <td>{l.signed_coverage_gap >= 0 ? "+" : ""}{(l.signed_coverage_gap * 100).toFixed(2)}%</td>
                    <td>{l.mean_interval_width_months} mo</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    );
  }

  // 5. BASELINES & PAIRED BOOTSTRAP STATISTICAL ANALYSIS
  const ctrl = baseData?.controlled_baselines || [];
  const lit = baseData?.literature_benchmarks || [];
  const evaledRuns = (expData?.experiments || []).filter((e: any) => e.test_mae !== null || e.best_val_mae !== null);

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="text-xs font-bold text-[#7e8a9f] uppercase tracking-wider">OSGA-Net / Controlled Benchmarks & Significance</div>
          <h1 className="text-2xl font-extrabold text-[#1a253c] dark:text-slate-100 mt-1">Baseline Comparison & Paired Bootstrap</h1>
          <p className="text-xs text-[#8c98ad] mt-1">Section VI-A controlled re-implementations kept strictly separate from Table IV literature results.</p>
        </div>
        {splitBadge}
      </div>

      {/* Controlled Suite Table */}
      <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 overflow-x-auto space-y-3">
        <div className="flex justify-between items-center">
          <h3 className="text-sm font-bold">Section VI-A Controlled Baseline Suite ({split} · {baseData?.split_protocol})</h3>
        </div>
        <table className="w-full text-xs text-left">
          <thead className="text-[10px] uppercase text-[#8c98ad] border-b border-[#e9edf5] dark:border-slate-800">
            <tr><th className="py-2">Model</th><th>Status</th><th>MAE</th><th>RMSE</th><th>Acc ±6m</th><th>Acc ±12m</th><th>Duration</th></tr>
          </thead>
          <tbody className="divide-y divide-[#f1f5f9] dark:divide-slate-800 font-mono">
            {[...(baseData?.proposed_osga ? [baseData.proposed_osga] : []), ...ctrl].map((r: any) => (
              <tr key={r.label}>
                <td className="py-2 font-sans font-bold">{r.label}</td>
                <td><span className={`px-2 py-0.5 rounded-full text-[10px] font-sans font-bold ${r.status === "completed" ? "bg-emerald-50 text-emerald-700" : "bg-amber-50 text-amber-700"}`}>{r.status === "completed" ? "Evaluated" : "Pending Training"}</span></td>
                <td className="font-bold text-[#6378ec]">{r.mae !== null ? `${r.mae.toFixed(2)}m` : "Pending"}</td>
                <td>{r.rmse !== null ? `${r.rmse.toFixed(2)}m` : "Pending"}</td>
                <td>{r.acc6 !== null ? `${r.acc6.toFixed(1)}%` : "Pending"}</td>
                <td>{r.acc12 !== null ? `${r.acc12.toFixed(1)}%` : "Pending"}</td>
                <td>{r.duration_sec ? `${(r.duration_sec / 60).toFixed(0)}m` : "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Paired Bootstrap Tool */}
      <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-bold">Paired Bootstrap Significance Test (Section VI-E)</h3>
            <p className="text-[11px] text-[#8c98ad]">Computes ΔMAE = MAE(A) − MAE(B) over paired residuals (1,000 default resamples).</p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select value={bootA} onChange={(e) => setBootA(e.target.value)} className="px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-800">
              {evaledRuns.map((e: any) => <option key={e.experiment_id} value={e.experiment_id}>{e.experiment_id}</option>)}
            </select>
            <span>vs</span>
            <select value={bootB} onChange={(e) => setBootB(e.target.value)} className="px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-800">
              {evaledRuns.map((e: any) => <option key={e.experiment_id} value={e.experiment_id}>{e.experiment_id}</option>)}
            </select>
            <input type="number" min={100} max={5000} step={100} value={nResamples} onChange={(e) => setNResamples(Number(e.target.value))} className="w-20 px-2 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-transparent font-mono" />
            <button type="button" onClick={handleBootstrap} disabled={bootLoading} className="px-4 py-1.5 rounded-xl bg-[#6378ec] text-white font-bold">
              {bootLoading ? "Computing..." : "Run Bootstrap"}
            </button>
          </div>
        </div>

        {bootResult && (
          bootResult.incomplete ? (
            <div className="p-3 rounded-xl bg-amber-50 text-amber-800 text-xs">{bootResult.message}</div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
              <div className="lg:col-span-5 grid grid-cols-2 gap-3 text-xs">
                <div className="p-3 rounded-xl bg-[#f7f9fd] dark:bg-slate-800"><div className="text-[#8c98ad]">MAE ({bootResult.run_a})</div><div className="text-lg font-extrabold font-mono">{bootResult.mae_a}m</div></div>
                <div className="p-3 rounded-xl bg-[#f7f9fd] dark:bg-slate-800"><div className="text-[#8c98ad]">MAE ({bootResult.run_b})</div><div className="text-lg font-extrabold font-mono">{bootResult.mae_b}m</div></div>
                <div className="p-3 rounded-xl bg-[#f7f9fd] dark:bg-slate-800"><div className="text-[#8c98ad]">Mean Diff & 95% CI</div><div className="font-bold font-mono">{bootResult.mean_diff.toFixed(3)}m [{bootResult.ci95[0].toFixed(3)}, {bootResult.ci95[1].toFixed(3)}]</div></div>
                <div className="p-3 rounded-xl bg-[#f7f9fd] dark:bg-slate-800"><div className="text-[#8c98ad]">Statistical Significance</div><div className={`font-extrabold ${bootResult.significant ? "text-emerald-600" : "text-amber-600"}`}>{bootResult.significant ? "Significant (Excludes 0)" : "Not Significant (CI Crosses 0)"}</div></div>
              </div>
              <div className="lg:col-span-7 h-48">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={bootResult.histogram || []}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                    <XAxis dataKey="bin_center" tick={{ fontSize: 9 }} />
                    <YAxis tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Bar dataKey="count" name="Bootstrap Samples" fill="#6378ec" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )
        )}
      </div>

      {/* Published Literature Separate Table */}
      <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 overflow-x-auto space-y-2">
        <h3 className="text-sm font-bold">Published Literature Benchmarks (Table IV — Separate Official RSNA 200-Test Protocol)</h3>
        <p className="text-[11px] text-[#8c98ad]">{baseData?.disclaimer}</p>
        <table className="w-full text-xs text-left">
          <thead className="text-[10px] uppercase text-[#8c98ad] border-b border-[#e9edf5] dark:border-slate-800">
            <tr><th className="py-2">Method</th><th>Year</th><th>Reported MAE/MAD</th><th>Reference</th></tr>
          </thead>
          <tbody className="divide-y divide-[#f1f5f9] dark:divide-slate-800">
            {lit.map((l: any) => (
              <tr key={l.method} className={l.is_proposed_model ? "bg-indigo-50/50 dark:bg-indigo-950/30 font-bold" : ""}>
                <td className="py-2">{l.method}</td>
                <td className="font-mono">{l.year}</td>
                <td className="font-mono text-[#6378ec]">{l.mae !== null ? `${l.mae.toFixed(2)}m` : "Pending"}</td>
                <td className="text-[#78859b]">{l.reference}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
