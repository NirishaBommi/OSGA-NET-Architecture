import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
} from "recharts";
import { CheckCircle2, Database, Eye, Image as ImageIcon, RefreshCw, Search } from "lucide-react";
import {
  fetchDatasetSummary, fetchDatasetSamples, validateDataset, datasetImageUrl,
} from "../../services/api";

interface Props {
  onSelectForXai?: (sampleId: string, sex: "male" | "female", targetTab: "landmarks" | "graph" | "analyze") => void;
}

export const DatasetExplorerPanel: React.FC<Props> = ({ onSelectForXai }) => {
  const [split, setSplit] = useState("all");
  const [sex, setSex] = useState("all");
  const [search, setSearch] = useState("");
  const [ageMin, setAgeMin] = useState("");
  const [ageMax, setAgeMax] = useState("");
  const [page, setPage] = useState(1);
  const [selectedSample, setSelectedSample] = useState<any | null>(null);
  const [previewMode, setPreviewMode] = useState<"raw" | "clahe">("clahe");
  const [deepReport, setDeepReport] = useState<any | null>(null);
  const [validatingDeep, setValidatingDeep] = useState(false);

  const { data: summary } = useQuery({ queryKey: ["datasetSummary"], queryFn: fetchDatasetSummary });
  const { data: samplesResp, isLoading } = useQuery({
    queryKey: ["datasetSamples", split, sex, search, ageMin, ageMax, page],
    queryFn: () => fetchDatasetSamples({
      split,
      sex,
      search,
      age_min: ageMin ? Number(ageMin) : undefined,
      age_max: ageMax ? Number(ageMax) : undefined,
      page,
      limit: 12,
    }),
  });

  const handleDeepValidate = async () => {
    setValidatingDeep(true);
    try {
      const rep = await validateDataset(true);
      setDeepReport(rep);
    } finally {
      setValidatingDeep(false);
    }
  };

  const splitChartData = summary?.splits
    ? ["train", "val", "test"]
        .filter((s) => summary.splits[s])
        .map((s) => ({
          name: s.toUpperCase(),
          Male: summary.splits[s].male_count,
          Female: summary.splits[s].female_count,
          Total: summary.splits[s].count,
        }))
    : [];

  const samples = samplesResp?.samples || [];
  const totalFiltered = samplesResp?.total || 0;
  const activePreview = selectedSample || samples[0] || null;
  const checks = deepReport?.integrity_checks || summary?.integrity_checks || {};

  return (
    <div className="space-y-6">
      {/* Header + Deep Integrity Button */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="text-xs font-bold text-[#7e8a9f] uppercase tracking-wider">OSGA-Net / RSNA Dataset</div>
          <h1 className="text-2xl font-extrabold text-[#1a253c] dark:text-slate-100 mt-1 tracking-tight">Dataset Explorer & Integrity</h1>
          <p className="text-xs text-[#8c98ad] mt-1">Manifest-verified RSNA radiographs, preprocessing checks, and stratified cohort distributions.</p>
        </div>
        <button
          type="button"
          onClick={handleDeepValidate}
          disabled={validatingDeep}
          className="px-4 py-2 bg-[#142042] hover:bg-[#1e2e5c] text-white text-xs font-bold rounded-xl flex items-center gap-2 shadow-sm transition disabled:opacity-60"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${validatingDeep ? "animate-spin" : ""}`} />
          {validatingDeep ? "Decoding All PNGs..." : "Run Deep Image Check"}
        </button>
      </div>

      {/* KPI Row (Real Verified Counts from Active Manifest + On-Disk Kaggle Test) */}
      <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-4">
        {[
          {
            label: "Active Labeled Total",
            val: summary?.total_samples?.toLocaleString() ?? "—",
            sub: summary?.raw_test_info?.count
              ? `+ ${summary.raw_test_info.count.toLocaleString()} unlabeled test PNGs`
              : "From splits.csv manifest",
          },
          {
            label: "Training Split",
            val: summary?.splits?.train?.count?.toLocaleString() ?? "—",
            sub: `M: ${summary?.splits?.train?.male_count ?? 0} · F: ${summary?.splits?.train?.female_count ?? 0}`,
          },
          {
            label: "Validation Split",
            val: summary?.splits?.val?.count?.toLocaleString() ?? "—",
            sub: `M: ${summary?.splits?.val?.male_count ?? 0} · F: ${summary?.splits?.val?.female_count ?? 0} · Table II ref: ${(summary?.paper_reference?.val?.total ?? 1425).toLocaleString()}`,
          },
          {
            label: "Held-Out Dev Test",
            val: summary?.splits?.test?.count?.toLocaleString() ?? "—",
            sub: `M: ${summary?.splits?.test?.male_count ?? 0} · F: ${summary?.splits?.test?.female_count ?? 0}`,
          },
          {
            label: "Kaggle Test (Unlabeled)",
            val: (summary?.raw_test_info?.count ?? summary?.raw_unlabeled_test_count ?? 0).toLocaleString(),
            sub: `M: ${summary?.raw_test_info?.male_count ?? 0} · F: ${summary?.raw_test_info?.female_count ?? 0} · ${summary?.raw_test_info?.images_present ?? 0} PNGs on disk`,
          },
          {
            label: "Integrity Status",
            val: summary?.available ? "Verified" : "Issues",
            sub: `Missing: ${checks.missing_images ?? 0} · Corrupt: ${checks.corrupt_images ?? 0} · Leaks: ${checks.split_leakage_count ?? 0}`,
          },
        ].map((k) => (
          <div key={k.label} className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800 shadow-xs">
            <div className="text-[11px] font-bold text-[#8c98ad] uppercase tracking-wider">{k.label}</div>
            <div className="text-xl font-extrabold text-[#1a253c] dark:text-slate-100 mt-1">{k.val}</div>
            <div className="text-[11px] text-[#78859b] mt-1">{k.sub}</div>
          </div>
        ))}
      </div>

      {/* Paper Table II Reference Breakdown */}
      {summary?.paper_reference && (
        <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800 shadow-xs">
          <div className="text-[11px] font-bold text-[#8c98ad] uppercase tracking-wider mb-3">
            Paper Table II Reference · Published RSNA Cohort ({summary.paper_reference.total?.total?.toLocaleString()} Total)
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
            <div className="p-3 rounded-xl bg-[#f7f9fd] dark:bg-slate-800/60">
              <div className="text-[10px] font-bold uppercase text-[#8c98ad]">Official Training</div>
              <div className="text-base font-extrabold text-[#1a253c] dark:text-slate-100 mt-0.5">{summary.paper_reference.train?.total?.toLocaleString()}</div>
              <div className="text-[11px] text-[#78859b]">M: {summary.paper_reference.train?.male?.toLocaleString()} (54.2%) · F: {summary.paper_reference.train?.female?.toLocaleString()} (45.8%) · On Disk (Labeled)</div>
            </div>
            <div className="p-3 rounded-xl bg-[#f7f9fd] dark:bg-slate-800/60">
              <div className="text-[10px] font-bold uppercase text-[#8c98ad]">Official Validation</div>
              <div className="text-base font-extrabold text-[#1a253c] dark:text-slate-100 mt-0.5">{summary.paper_reference.val?.total?.toLocaleString()}</div>
              <div className="text-[11px] text-[#78859b]">M: {summary.paper_reference.val?.male?.toLocaleString()} (54.2%) · F: {summary.paper_reference.val?.female?.toLocaleString()} (45.8%) · Absent on disk (active val uses {summary?.splits?.val?.count?.toLocaleString() ?? 1262})</div>
            </div>
            <div className="p-3 rounded-xl bg-[#f7f9fd] dark:bg-slate-800/60">
              <div className="text-[10px] font-bold uppercase text-[#8c98ad]">Official Kaggle Test</div>
              <div className="text-base font-extrabold text-[#1a253c] dark:text-slate-100 mt-0.5">{summary.paper_reference.test?.total?.toLocaleString()}</div>
              <div className="text-[11px] text-[#78859b]">M: {summary.paper_reference.test?.male?.toLocaleString()} (50.0%) · F: {summary.paper_reference.test?.female?.toLocaleString()} (50.0%) · On Disk ({summary?.raw_test_info?.images_present ?? 200} PNGs, Labels Absent)</div>
            </div>
          </div>
        </div>
      )}

      {/* Charts: Age Histogram + Split Sex Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 shadow-xs">
          <h3 className="text-sm font-bold text-[#1a253c] dark:text-slate-100 mb-1">Bone Age Distribution by Sex (12-Month Bins)</h3>
          <p className="text-[11px] text-[#8c98ad] mb-4">Real age & biological sex histogram across all {summary?.total_samples?.toLocaleString() ?? 0} labeled RSNA radiographs.</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={summary?.age_histogram || []}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                <XAxis dataKey="label" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="male" name="Male" stackId="a" fill="#4f46e5" radius={[0, 0, 0, 0]} />
                <Bar dataKey="female" name="Female" stackId="a" fill="#ec4899" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 shadow-xs flex flex-col justify-between">
          <div>
            <h3 className="text-sm font-bold text-[#1a253c] dark:text-slate-100 mb-1">Split & Metadata Integrity</h3>
            <p className="text-[11px] text-[#8c98ad] mb-3">Train/Val/Test sex counts & resolution envelope.</p>
            <div className="h-44">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={splitChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" opacity={0.4} />
                  <XAxis dataKey="name" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Bar dataKey="Male" fill="#2563eb" />
                  <Bar dataKey="Female" fill="#f472b6" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
          {checks.resolution_summary && (
            <div className="mt-3 p-3 rounded-xl bg-[#f7f9fd] dark:bg-slate-800/60 text-[11px] space-y-1 text-[#55637e] dark:text-slate-300">
              <div className="flex items-center gap-1.5 font-bold text-[#1a253c] dark:text-slate-100">
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" />
                PNG Resolution & Preprocessing
              </div>
              <div>Width: {checks.resolution_summary.min_width}–{checks.resolution_summary.max_width} px | Height: {checks.resolution_summary.min_height}–{checks.resolution_summary.max_height} px</div>
              <div>Pipeline: Grayscale → CLAHE (2.0, 8×8) → Median Pad → Resize → ImageNet RGB</div>
            </div>
          )}
        </div>
      </div>

      {/* Filterable Sample Browser + Interactive Radiograph Preview */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 shadow-xs space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-bold text-[#1a253c] dark:text-slate-100 flex items-center gap-2">
              <Database className="w-4 h-4 text-[#6378ec]" />
              Radiograph Records ({totalFiltered.toLocaleString()} matching)
            </h3>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <div className="relative">
                <Search className="w-3.5 h-3.5 absolute left-2.5 top-2.5 text-[#9aa6bd]" />
                <input
                  value={search}
                  onChange={(e) => { setSearch(e.target.value); setPage(1); }}
                  placeholder="Case ID..."
                  className="pl-8 pr-3 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-transparent text-xs w-28"
                />
              </div>
              <select value={split} onChange={(e) => { setSplit(e.target.value); setPage(1); }} className="px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-800 text-xs">
                <option value="all">All Splits</option>
                <option value="train">Train</option>
                <option value="val">Val</option>
                <option value="test">Test</option>
              </select>
              <select value={sex} onChange={(e) => { setSex(e.target.value); setPage(1); }} className="px-2.5 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-white dark:bg-slate-800 text-xs">
                <option value="all">All Sexes</option>
                <option value="male">Male</option>
                <option value="female">Female</option>
              </select>
              <input value={ageMin} onChange={(e) => { setAgeMin(e.target.value); setPage(1); }} placeholder="Min mo" type="number" className="px-2 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-transparent text-xs w-20" />
              <input value={ageMax} onChange={(e) => { setAgeMax(e.target.value); setPage(1); }} placeholder="Max mo" type="number" className="px-2 py-1.5 rounded-lg border border-[#e2e8f0] dark:border-slate-700 bg-transparent text-xs w-20" />
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="text-[10px] uppercase text-[#8c98ad] border-b border-[#e9edf5] dark:border-slate-800">
                <tr>
                  <th className="py-2 px-2">ID</th>
                  <th className="py-2 px-2">Split</th>
                  <th className="py-2 px-2">Sex</th>
                  <th className="py-2 px-2">Bone Age</th>
                  <th className="py-2 px-2">Dimensions</th>
                  <th className="py-2 px-2 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#f1f5f9] dark:divide-slate-800/70">
                {isLoading ? (
                  <tr><td colSpan={6} className="py-6 text-center text-[#8c98ad]">Loading manifest records...</td></tr>
                ) : samples.map((s: any) => (
                  <tr
                    key={s.id}
                    onClick={() => setSelectedSample(s)}
                    className={`cursor-pointer hover:bg-[#f4f6ff] dark:hover:bg-slate-800/50 ${activePreview?.id === s.id ? "bg-[#edf0ff]/70 dark:bg-slate-800" : ""}`}
                  >
                    <td className="py-2 px-2 font-mono font-bold">{s.id}</td>
                    <td className="py-2 px-2 uppercase text-[10px] font-semibold">{s.split}</td>
                    <td className="py-2 px-2 capitalize">{s.sex}</td>
                    <td className="py-2 px-2 font-mono">{s.boneage_months}m ({s.boneage_formatted})</td>
                    <td className="py-2 px-2 font-mono text-[11px]">{s.width ? `${s.width}×${s.height}` : "—"}</td>
                    <td className="py-2 px-2 text-right">
                      <button type="button" onClick={(e) => { e.stopPropagation(); setSelectedSample(s); }} className="text-[#6378ec] hover:underline font-semibold">
                        Preview
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="flex items-center justify-between pt-2 text-xs text-[#78859b]">
            <span>Page {page} of {Math.max(1, Math.ceil(totalFiltered / 12))}</span>
            <div className="flex gap-2">
              <button type="button" disabled={page <= 1} onClick={() => setPage((p) => p - 1)} className="px-3 py-1 rounded-lg border border-[#e2e8f0] dark:border-slate-700 disabled:opacity-40">Prev</button>
              <button type="button" disabled={page * 12 >= totalFiltered} onClick={() => setPage((p) => p + 1)} className="px-3 py-1 rounded-lg border border-[#e2e8f0] dark:border-slate-700 disabled:opacity-40">Next</button>
            </div>
          </div>
        </div>

        <div className="lg:col-span-5 bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 shadow-xs space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-sm font-bold text-[#1a253c] dark:text-slate-100">
              <ImageIcon className="w-4 h-4 text-[#6378ec]" />
              {activePreview ? `Radiograph #${activePreview.id}` : "Select a Sample"}
            </div>
            <div className="flex rounded-lg border border-[#e2e8f0] dark:border-slate-700 p-0.5 text-[11px]">
              {(["raw", "clahe"] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setPreviewMode(m)}
                  className={`px-2.5 py-1 rounded-md font-bold uppercase ${previewMode === m ? "bg-[#6378ec] text-white" : "text-[#78859b]"}`}
                >
                  {m === "raw" ? "Raw" : "CLAHE 384"}
                </button>
              ))}
            </div>
          </div>

          {activePreview ? (
            <>
              <div className="bg-black rounded-xl overflow-hidden flex items-center justify-center h-72 border border-slate-800">
                <img
                  src={datasetImageUrl(activePreview.id, previewMode, 384)}
                  alt={`RSNA ${activePreview.id}`}
                  className="max-h-full max-w-full object-contain"
                />
              </div>
              <div className="grid grid-cols-2 gap-2 text-xs bg-[#f7f9fd] dark:bg-slate-800/60 p-3 rounded-xl">
                <div><span className="text-[#8c98ad]">Split:</span> <strong className="uppercase">{activePreview.split}</strong></div>
                <div><span className="text-[#8c98ad]">Sex:</span> <strong className="capitalize">{activePreview.sex}</strong></div>
                <div><span className="text-[#8c98ad]">Bone Age:</span> <strong>{activePreview.boneage_months} mo ({activePreview.boneage_formatted})</strong></div>
                <div><span className="text-[#8c98ad]">Dimensions:</span> <strong>{activePreview.width}×{activePreview.height}</strong></div>
                <div className="col-span-2"><span className="text-[#8c98ad]">Chronological Age:</span> <strong>{activePreview.chron_months !== null ? `${activePreview.chron_months} mo` : "N/A (omitted in RSNA)"}</strong></div>
              </div>
              {onSelectForXai && (
                <div className="flex flex-wrap gap-2">
                  <button type="button" onClick={() => onSelectForXai(activePreview.id, activePreview.sex, "analyze")} className="flex-1 px-3 py-2 rounded-xl bg-[#6378ec] hover:bg-[#5267dc] text-white text-xs font-bold flex items-center justify-center gap-1.5">
                    <Eye className="w-3.5 h-3.5" /> Predict
                  </button>
                  <button type="button" onClick={() => onSelectForXai(activePreview.id, activePreview.sex, "landmarks")} className="px-3 py-2 rounded-xl border border-[#e2e8f0] dark:border-slate-700 text-xs font-bold hover:bg-[#f4f6ff] dark:hover:bg-slate-800">
                    Landmarks
                  </button>
                  <button type="button" onClick={() => onSelectForXai(activePreview.id, activePreview.sex, "graph")} className="px-3 py-2 rounded-xl border border-[#e2e8f0] dark:border-slate-700 text-xs font-bold hover:bg-[#f4f6ff] dark:hover:bg-slate-800">
                    Graph GAT
                  </button>
                </div>
              )}
            </>
          ) : (
            <div className="h-72 flex items-center justify-center text-xs text-[#8c98ad]">No sample selected.</div>
          )}
        </div>
      </div>
    </div>
  );
};
