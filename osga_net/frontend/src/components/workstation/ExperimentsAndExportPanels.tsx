import React, { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { CheckCircle2, Download, FileSpreadsheet, FileText, RefreshCw } from "lucide-react";
import { fetchPaperExport } from "../../services/api";

interface Props {
  activeRunId: string;
  split: "val" | "test";
}

export const ExperimentsAndExportPanels: React.FC<Props> = ({
  activeRunId, split,
}) => {
  const [regenerating, setRegenerating] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [activeTableKey, setActiveTableKey] = useState("table4_ablation_study");

  const { data: exportData, refetch: refetchExport, isLoading: loadingExport } = useQuery({
    queryKey: ["paperExport", activeRunId, split],
    queryFn: () => fetchPaperExport(activeRunId, split, false),
  });

  const handleRegenerateExport = async () => {
    setRegenerating(true);
    try {
      await fetchPaperExport(activeRunId, split, true);
      await refetchExport();
      setStatusMsg(`Regenerated IEEE paper export bundle for ${activeRunId} (${split}).`);
    } catch (e: any) {
      alert(e.message || "Export failed");
    } finally {
      setRegenerating(false);
    }
  };

  const tables = exportData?.tables || {};
  const tableKeys = Object.keys(tables);
  const activeRows = tables[activeTableKey] || (tableKeys.length ? tables[tableKeys[0]] : []);
  const figures = exportData?.figures || [];

  return (
    <div className="space-y-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <div className="text-xs font-bold text-[#7e8a9f] uppercase tracking-wider">OSGA-Net / Publication Bundle · {activeRunId} ({split})</div>
            <h1 className="text-2xl font-extrabold text-[#1a253c] dark:text-slate-100 mt-1">IEEE Paper Tables & 300-DPI Figures</h1>
            <p className="text-xs text-[#8c98ad] mt-1">All tables and Matplotlib figures are generated strictly from real saved experiment artifacts.</p>
          </div>
          <div className="flex flex-wrap gap-2 text-xs">
            <button type="button" onClick={handleRegenerateExport} disabled={regenerating} className="px-4 py-2 rounded-xl bg-[#6378ec] text-white font-bold flex items-center gap-1.5">
              <RefreshCw className={`w-3.5 h-3.5 ${regenerating ? "animate-spin" : ""}`} />
              {regenerating ? "Generating..." : "Regenerate Bundle"}
            </button>
            {exportData?.xlsx_url && (
              <a href={exportData.xlsx_url} className="px-3.5 py-2 rounded-xl bg-emerald-600 text-white font-bold flex items-center gap-1.5">
                <FileSpreadsheet className="w-3.5 h-3.5" /> Excel (.xlsx)
              </a>
            )}
            {exportData?.pdf_report_url && (
              <a href={exportData.pdf_report_url} className="px-3.5 py-2 rounded-xl bg-[#142042] text-white font-bold flex items-center gap-1.5">
                <FileText className="w-3.5 h-3.5" /> Full PDF Report
              </a>
            )}
          </div>
        </div>

        {statusMsg && <div className="p-3 rounded-xl bg-emerald-50 border border-emerald-200 text-emerald-800 text-xs font-semibold">{statusMsg}</div>}

        {loadingExport ? (
          <div className="p-12 text-center text-xs text-[#8c98ad]">Building IEEE publication tables, 300-DPI PNG/PDF plots, and PDF report...</div>
        ) : (
          <>
            {/* Pending / Complete Status Manifest */}
            {exportData?.manifest && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
                <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
                  <div className="font-bold text-emerald-700 mb-1 flex items-center gap-1.5"><CheckCircle2 className="w-4 h-4" /> Generated Outputs ({exportData.manifest.complete?.length ?? 0})</div>
                  <div className="max-h-24 overflow-y-auto font-mono text-[11px] text-[#55637e] dark:text-slate-300">{exportData.manifest.complete?.join(" · ")}</div>
                </div>
                <div className="bg-white dark:bg-slate-900 rounded-2xl p-4 border border-[#e9edf5] dark:border-slate-800">
                  <div className="font-bold text-amber-700 mb-1">Pending Items ({exportData.manifest.pending?.length ?? 0})</div>
                  <div className="max-h-24 overflow-y-auto font-mono text-[11px] text-[#78859b]">{exportData.manifest.pending?.join(" · ") || "None"}</div>
                </div>
              </div>
            )}

            {/* 8 IEEE Tables Selector & Preview */}
            <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap gap-1.5">
                  {tableKeys.map((k) => (
                    <button key={k} type="button" onClick={() => setActiveTableKey(k)} className={`px-3 py-1.5 rounded-lg text-xs font-bold ${activeTableKey === k ? "bg-[#6378ec] text-white" : "bg-[#f7f9fd] dark:bg-slate-800 text-[#55637e] dark:text-slate-300"}`}>
                      {k.replace(/_/g, " ")}
                    </button>
                  ))}
                </div>
                <div className="flex gap-2 text-xs">
                  <a href={`/api/export/file?path=paper/tables/${activeTableKey}.csv`} className="px-3 py-1 rounded-lg border border-[#e2e8f0] dark:border-slate-700 font-bold flex items-center gap-1"><Download className="w-3 h-3" /> CSV</a>
                  <a href={`/api/export/file?path=paper/tables/${activeTableKey}.json`} className="px-3 py-1 rounded-lg border border-[#e2e8f0] dark:border-slate-700 font-bold flex items-center gap-1"><Download className="w-3 h-3" /> JSON</a>
                </div>
              </div>

              {activeRows && activeRows.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full text-xs text-left">
                    <thead className="text-[10px] uppercase text-[#8c98ad] border-b border-[#e9edf5] dark:border-slate-800">
                      <tr>{Object.keys(activeRows[0]).map((c) => <th key={c} className="py-2 px-2">{c}</th>)}</tr>
                    </thead>
                    <tbody className="divide-y divide-[#f1f5f9] dark:divide-slate-800 font-mono">
                      {activeRows.map((row: any, ri: number) => (
                        <tr key={ri}>{Object.keys(activeRows[0]).map((c) => <td key={c} className="py-1.5 px-2">{String(row[c] ?? "—")}</td>)}</tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            {/* 300 DPI Figure Gallery */}
            <div className="bg-white dark:bg-slate-900 rounded-2xl p-5 border border-[#e9edf5] dark:border-slate-800 space-y-4">
              <h3 className="text-sm font-bold">Publication Figures Gallery (300 DPI PNG & PDF)</h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {figures.map((fig: any) => (
                  <div key={fig.id} className="rounded-xl border border-[#e9edf5] dark:border-slate-800 p-3 space-y-2">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-bold">{fig.title}</span>
                      <div className="flex gap-2">
                        <a href={fig.png_url} download className="text-[#6378ec] font-bold hover:underline">PNG</a>
                        {fig.pdf_url && <a href={fig.pdf_url} download className="text-emerald-600 font-bold hover:underline">PDF</a>}
                      </div>
                    </div>
                    <img src={fig.png_url} alt={fig.title} className="w-full rounded-lg bg-white border border-slate-100" />
                  </div>
                ))}
              </div>
            </div>
          </>
        )}
      </div>
  );
};
