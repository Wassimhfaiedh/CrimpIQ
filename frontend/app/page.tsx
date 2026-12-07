"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import { Activity, AlertTriangle, CheckCircle, ChevronLeft, ChevronRight, ClipboardCheck, Download, Factory, FileUp, History, LayoutDashboard, Layers, LoaderCircle, Search, Server, X } from "lucide-react";
const API = (process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");
const LABELS = ["OK", "Missing Strands", "Crimped Insulation"] as const;
const COLORS: Record<string, string> = { OK: "#059669", "Missing Strands": "#d97706", "Crimped Insulation": "#dc2626" };
const PAGE_SIZE = 20;
type View = "overview" | "all" | "normal" | "defective" | "review" | "history";
type ReviewDecision = "Reviewed OK" | "Reviewed NOK";
type Product = {
    inspection_id: number;
    human_decision: "OK" | "NOK" | null;
    defect_type: string | null;
    reviewed_at: string | null;
    crimp_id: string;
    prediction: string;
    class_id: number;
    quality: string;
    confidence: number;
    actual_class: string | null;
    probabilities: Record<string, number>;
    signal: number[];
};
type BatchResult = {
    batch_id: string;
    model_version: string;
    total: number;
    normal_count: number;
    defective_count: number;
    defect_rate: number;
    distribution: Record<string, number>;
    latency_ms: number | null;
    avg_latency_ms: number | null;
    accuracy: number | null;
    labeled_count: number;
    normal_products: Product[];
    defective_products: Product[];
};
type BatchHistory = {
    batch_id: string;
    filename: string | null;
    created_at: string;
    total: number;
    normal_count: number;
    defective_count: number;
    reviewed_count: number;
};
type SavedFeedback = { inspection_id: number; human_decision: "OK" | "NOK"; defect_type: string | null; reviewed_at: string };
const navigation = [
    { id: "overview" as View, label: "Overview", icon: LayoutDashboard },
    { id: "all" as View, label: "All Products", icon: Layers },
    { id: "normal" as View, label: "Normal Products", icon: CheckCircle },
    { id: "defective" as View, label: "Defective Products", icon: AlertTriangle },
    { id: "review" as View, label: "Manual Review", icon: ClipboardCheck },
    { id: "history" as View, label: "Inspection History", icon: History },
];
const panel = "rounded-xl border border-slate-200 bg-white shadow-sm";
const primary = "inline-flex items-center justify-center gap-2 rounded-lg bg-cyan-700 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-cyan-800 disabled:cursor-not-allowed disabled:opacity-40";
const secondary = "inline-flex items-center justify-center gap-2 rounded-lg border border-slate-200 bg-white px-3 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40";
function exportCSV(products: Product[], name: string, decisions: Record<string, ReviewDecision> = {}) {
    const escape = (v: unknown) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    // Avoid spreadsheet formula interpretation for untrusted uploaded identifiers.
    const safeId = (id: string) => /^[\s]*[=+\-@]/.test(id) ? `'${id}` : id;
    const header = ["CrimpID", "Prediction", "Quality", "Confidence", "Actual_Class", "Operator_Review", "Operator_Defect_Type", "Reviewed_At_UTC", "Inspection_ID", ...LABELS.map(x => `${x}_Probability`), ...Array.from({ length: 500 }, (_, i) => `f${i}`)];
    const rows = products.map(p => [safeId(p.crimp_id), p.prediction, p.quality, p.confidence, p.actual_class, Object.prototype.hasOwnProperty.call(decisions, p.crimp_id) ? decisions[p.crimp_id] : "", p.defect_type, p.reviewed_at, p.inspection_id, ...LABELS.map(l => p.probabilities[l]), ...p.signal]);
    const csv = [header, ...rows].map(r => r.map(escape).join(",")).join("\r\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function QualityBadge({ product }: {
    product: Product;
}) {
    return <span className={`inline-flex rounded-md px-2.5 py-1 text-xs font-semibold ${product.quality === "OK" ? "bg-emerald-50 text-emerald-700" : "bg-red-50 text-red-700"}`}>
        {product.quality}
    </span>;
}
// Shared force chart: real individual signals or class-average signals.
type CurveSeries = {
    label: string;
    signal: number[];
    color: string;
};
function CurvePlot({ series }: {
    series: CurveSeries[];
}) {
    if (!series.length || series.some(s => s.signal.length !== 500))
        return null;
    const left = 76, top = 22, w = 680, h = 245;
    const values = series.flatMap(s => s.signal);
    const lo = Math.min(...values), hi = Math.max(...values);
    const pad = (hi - lo) * 0.05 || 1;
    const min = lo - pad, max = hi + pad;
    const x = (i: number) => left + i / 499 * w;
    const y = (v: number) => top + (max - v) / (max - min) * h;
    return (<svg viewBox="0 0 790 325" className="w-full" role="img" aria-label={series.map(s => s.label).join(', ') + ' force curves'}>
      {Array.from({ length: 6 }, (_, i) => {
            const v = max - i * (max - min) / 5;
            return (<g key={i}>
            <line x1={left} x2={left + w} y1={y(v)} y2={y(v)} stroke="#e2e8f0" strokeDasharray="4 4"/>
            <text x={left - 10} y={y(v) + 4} textAnchor="end" fontSize="12" fill="#64748b">
                {v.toFixed(0)}
            </text>
          </g>);
        })}
      {[0, 100, 200, 300, 400, 499].map(i => (<g key={i}>
          <line x1={x(i)} x2={x(i)} y1={top} y2={top + h} stroke="#e2e8f0" strokeDasharray="4 4"/>
          <text x={x(i)} y={top + h + 20} textAnchor="middle" fontSize="11" fill="#64748b">
                {i}
            </text>
        </g>))}
      <path d={`M${left} ${top} V${top + h} H${left + w}`} fill="none" stroke="#94a3b8"/>
      {series.map(s => (<polyline key={s.label} points={s.signal.map((v, i) => `${x(i)},${y(v)}`).join(' ')} fill="none" stroke={s.color} strokeWidth="2.5" strokeLinejoin="round"/>))}
      <text x="416" y="315" textAnchor="middle" fontSize="12" fill="#475569">Sample index</text>
      <text transform="translate(16 145) rotate(-90)" textAnchor="middle" fontSize="12" fill="#475569">Force sensor value</text>
    </svg>);
}
function ForceChart({ signal }: {
    signal: number[];
}) {
    return <CurvePlot series={[{ label: "Measured", signal, color: "#2563eb" }]}/>;
}
// Class means computed only from the uploaded batch, not predefined curves.
function BatchCurves({ products }: {
    products: Product[];
}) {
    const groups = useMemo(() => LABELS.flatMap(label => {
        const members = products.filter(p => p.prediction === label);
        if (!members.length)
            return [];
        const sum = Array<number>(500).fill(0);
        for (const product of members) {
            product.signal.forEach((value, index) => { sum[index] += value; });
        }
        return [{ label, count: members.length, color: COLORS[label], signal: sum.map(v => v / members.length) }];
    }), [products]);
    if (!groups.length)
        return null;
    return (<section className={`${panel} p-5 sm:p-6`}>
      <h2 className="flex items-center gap-2 font-semibold"><Activity size={20} className="text-cyan-700"/> Mean force curves by predicted class</h2>
      <p className="mt-1 text-sm text-slate-500">Average of the 500 sensor values in each predicted quality group. Empty groups are omitted.</p>
      <div className="mt-5">
            <CurvePlot series={groups}/>
        </div>
      <div className="flex flex-wrap justify-center gap-4 text-xs text-slate-600">
        {groups.map(group => <span key={group.label} className="flex items-center gap-2"><span className="h-1 w-5 rounded" style={{ background: group.color }}/>{group.label} ({group.count})</span>)}
      </div>
    </section>);
}
function Distribution({ result }: {
    result: BatchResult;
}) {
    let start = 0;
    const segments = LABELS.map(label => { const end = start + (result.distribution[label] || 0) / result.total * 100; const segment = `${COLORS[label]} ${start}% ${end}%`; start = end; return segment; });
    return <section className={`${panel} p-5 sm:p-6`}>
    <h2 className="font-semibold">Predicted quality distribution</h2>
    <p className="mt-1 text-xs text-slate-500">Model predictions for this batch</p>
    <div className="mt-6 flex flex-col items-center gap-6 sm:flex-row">
      <div role="img" aria-label={LABELS.map(l => `${l}: ${result.distribution[l] || 0}`).join(", ")} className="relative flex h-40 w-40 shrink-0 items-center justify-center rounded-full" style={{ background: `conic-gradient(${segments.join(",")})` }}>
                <div className="flex h-[76%] w-[76%] flex-col items-center justify-center rounded-full bg-white">
                    <strong className="text-3xl tabular-nums">
                        {result.total}
                    </strong>
                    <span className="text-xs text-slate-500">Products</span>
                </div>
            </div>
      <div className="w-full flex-1 space-y-4">
                {LABELS.map(label => { const count = result.distribution[label] || 0; return <div key={label}>
                    <div className="flex items-center justify-between gap-3 text-sm">
                        <span className="flex items-center gap-2">
                            <span className="h-2.5 w-2.5 rounded-full" style={{ background: COLORS[label] }}/>
                            {label}
                        </span>
                        <span className="whitespace-nowrap font-semibold tabular-nums">
                            {count}
                            <span className="text-xs font-normal text-slate-500">({(count / result.total * 100).toFixed(1)}%)</span>
                        </span>
                    </div>
                    <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-slate-100">
                        <div className="h-full rounded-full" style={{ background: COLORS[label], width: `${count / result.total * 100}%` }}/>
                    </div>
                </div>; })}
            </div>
    </div>
  </section>;
}
function ProductDetail({ product, close }: {
    product: Product;
    close: () => void;
}) {
    return <section className={`${panel} scroll-mt-6 p-5 sm:p-6`} id="product-detail">
    <div className="flex items-start justify-between gap-3">
            <div>
                <div className="text-xs font-semibold uppercase tracking-wider text-cyan-700">Product inspection</div>
                <h2 className="mt-1 text-xl font-bold">CrimpID {product.crimp_id}</h2>
            </div>
            <button onClick={close} className={secondary} aria-label="Close product details">
                <X size={18}/>
            </button>
        </div>
    <div className="mt-5 grid gap-6 xl:grid-cols-3">
            <div className="min-w-0 xl:col-span-2">
                <h3 className="text-sm font-semibold">Force curve — Region of Interest</h3>
                <div className="mt-3">
                    <ForceChart signal={product.signal}/>
                </div>
                <div className="grid grid-cols-3 gap-2 text-sm">
                    {[["Points", product.signal.length], ["Minimum", Math.min(...product.signal).toFixed(1)], ["Maximum", Math.max(...product.signal).toFixed(1)]].map(([l, v]) => <div key={l} className="rounded-lg bg-slate-50 p-3">
                        <div className="text-xs text-slate-500">
                            {l}
                        </div>
                        <div className="mt-1 font-semibold tabular-nums">
                            {v}
                        </div>
                    </div>)}
                </div>
            </div>
    <div className="space-y-4 border-slate-200 xl:border-l xl:pl-6">
                <div className="flex items-center justify-between">
                    <span className="text-sm text-slate-500">Predicted quality</span>
                    <QualityBadge product={product}/>
                </div>
                <div className="text-xl font-bold">
                    {product.prediction}
                </div>
                <div>
                    <div className="text-xs text-slate-500">Model confidence (uncalibrated)</div>
                    <strong className="text-2xl tabular-nums">{product.confidence.toFixed(2)}%</strong>
                </div>
                {LABELS.map(label => <div key={label}>
                    <div className="mb-1 flex justify-between gap-2 text-xs">
                        <span>
                            {label}
                        </span>
                        <span>{product.probabilities[label].toFixed(2)}%</span>
                    </div>
                    <div className="h-2 overflow-hidden rounded-full bg-slate-100">
                        <div className="h-full" style={{ background: COLORS[label], width: `${Math.max(0, Math.min(100, product.probabilities[label]))}%` }}/>
                    </div>
                </div>)}
                {product.actual_class !== null && <div className="rounded-lg border border-slate-200 p-3 text-sm">
                    <div className="text-xs text-slate-500">Ground truth</div>
                    <div className="mt-1 font-semibold">
                        {product.actual_class}
                    </div>
                    <div className={`mt-1 text-xs ${product.actual_class === product.prediction ? "text-emerald-700" : "text-red-700"}`}>
                        {product.actual_class === product.prediction ? "Correct prediction" : "Incorrect prediction"}
                    </div>
                </div>}
            </div>
        </div>
  </section>;
}
function ReviewForm({ product, saving, onSave }: {
    product: Product;
    saving: boolean;
    onSave: (product: Product, decision: "OK" | "NOK", defectType: string | null) => Promise<void>;
}) {
    const [decision, setDecision] = useState<"" | "OK" | "NOK">(product.human_decision ?? "");
    const [defectType, setDefectType] = useState(product.defect_type ?? "");
    const [message, setMessage] = useState("");
    const [failed, setFailed] = useState(false);
    async function save() {
        if (!decision || saving) return;
        setMessage(""); setFailed(false);
        try {
            await onSave(product, decision, decision === "NOK" ? defectType || null : null);
            setMessage("Operator decision saved in database.");
        } catch (e) {
            setFailed(true);
            setMessage(e instanceof Error ? e.message : "Unable to save feedback.");
        }
    }
    return <section className={`${panel} mt-4 p-5`}>
        <h3 className="flex items-center gap-2 font-semibold"><ClipboardCheck size={18}/> Manual inspection — CrimpID {product.crimp_id}</h3>
        <p className="mt-2 text-sm text-slate-500">Record the decision after physically checking the product. AI prediction and expert ground truth stay unchanged.</p>
        <div className="mt-4 flex flex-wrap items-end gap-3">
            <label className="block text-xs font-medium text-slate-600">Operator decision
                <select disabled={saving} value={decision} onChange={e => { setDecision(e.target.value as "" | "OK" | "NOK"); setMessage(""); }} className="mt-1 block w-48 rounded-lg border border-slate-200 bg-white p-2.5 text-sm">
                    <option value="">Not reviewed</option><option value="OK">Reviewed OK</option><option value="NOK">Reviewed NOK</option>
                </select>
            </label>
            {decision === "NOK" && <label className="block text-xs font-medium text-slate-600">Confirmed defect type
                <select disabled={saving} value={defectType} onChange={e => { setDefectType(e.target.value); setMessage(""); }} className="mt-1 block w-52 rounded-lg border border-slate-200 bg-white p-2.5 text-sm">
                    <option value="">Unknown / not confirmed</option><option>Missing Strands</option><option>Crimped Insulation</option>
                </select>
            </label>}
            <button className={primary} disabled={!decision || saving} onClick={save}>{saving ? "Saving…" : "Save review"}</button>
        </div>
        {product.human_decision && <p className="mt-3 text-xs text-slate-600">Stored: Reviewed {product.human_decision}{product.defect_type ? ` · ${product.defect_type}` : ""}{product.reviewed_at ? ` · ${product.reviewed_at} UTC` : ""}</p>}
        {message && <p role="status" className={`mt-3 text-sm ${failed ? "text-red-700" : "text-emerald-700"}`}>{message}</p>}
        <p className="mt-3 text-xs text-slate-500">A NOK review without a confirmed defect type is not a complete multiclass training label. Saving again updates the latest stored decision.</p>
    </section>;
}
export default function Home() {
    const [view, setView] = useState<View>("overview");
    const [file, setFile] = useState<File | null>(null);
    const [result, setResult] = useState<BatchResult | null>(null);
    const [selected, setSelected] = useState<Product | null>(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");
    const [savingReview, setSavingReview] = useState(false);
    const [history, setHistory] = useState<BatchHistory[]>([]);
    const [historyLoading, setHistoryLoading] = useState(false);
    const [historyError, setHistoryError] = useState("");
    const [deletingHistory, setDeletingHistory] = useState(false);
    const [health, setHealth] = useState<"checking" | "online" | "offline">("checking");
    const [search, setSearch] = useState("");
    const [defect, setDefect] = useState("all");
    const [confidence, setConfidence] = useState("");
    const [reviewThreshold, setReviewThreshold] = useState("");
    const [decisions, setDecisions] = useState<Record<string, ReviewDecision>>({});
    const [sort, setSort] = useState("id");
    const [page, setPage] = useState(1);
    const fileInput = useRef<HTMLInputElement>(null);
    const detailRef = useRef<HTMLDivElement>(null);
    useEffect(() => {
        const controller = new AbortController();
        const timer = window.setTimeout(() => controller.abort(), 5000);
        fetch(`${API}/health`, { signal: controller.signal, cache: "no-store" }).then(async (r) => { if (!r.ok)
            throw new Error("Health check failed"); const data = await r.json(); setHealth(data.model_loaded === true && data.features === 500 ? "online" : "offline"); }).catch(() => setHealth("offline")).finally(() => window.clearTimeout(timer));
        return () => { window.clearTimeout(timer); controller.abort(); };
    }, []);
    const allProducts = useMemo(() => result ? [...result.normal_products, ...result.defective_products] : [], [result]);
    const threshold = reviewThreshold.trim() === "" ? null : Number(reviewThreshold);
    const reviewProducts = useMemo(() => threshold === null ? [] : allProducts.filter(p => p.confidence <= threshold), [allProducts, threshold]);
    const pendingReview = reviewProducts.filter(p => !Object.prototype.hasOwnProperty.call(decisions, p.crimp_id)).length;
    const products = view === "normal" ? result?.normal_products ?? [] : view === "defective" ? result?.defective_products ?? [] : view === "review" ? reviewProducts : allProducts;
    async function saveReview(product: Product, decision: "OK" | "NOK", defectType: string | null) {
        if (!result || savingReview) throw new Error("No active inspection or a review is being saved.");
        setSavingReview(true);
        try {
            const response = await fetch(`${API}/feedback`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ inspection_id: product.inspection_id, human_decision: decision, defect_type: defectType }) });
            const payload = await response.json().catch(() => null);
            if (!response.ok || !payload) throw new Error(typeof payload?.detail === "string" ? payload.detail : `Save failed (HTTP ${response.status}).`);
            const saved = payload as SavedFeedback;
            const update = (p: Product): Product => p.inspection_id === saved.inspection_id ? { ...p, human_decision: saved.human_decision, defect_type: saved.defect_type, reviewed_at: saved.reviewed_at } : p;
            setResult(previous => previous ? { ...previous, normal_products: previous.normal_products.map(update), defective_products: previous.defective_products.map(update) } : null);
            setSelected(previous => previous ? update(previous) : null);
            setDecisions(previous => Object.assign(Object.create(null), previous, { [product.crimp_id]: saved.human_decision === "OK" ? "Reviewed OK" : "Reviewed NOK" }));
        } finally { setSavingReview(false); }
    }
    function applyBatch(payload: BatchResult) {
        const items = [...payload.normal_products, ...payload.defective_products];
        if (items.length !== payload.total || items.some(p => !Number.isInteger(p.inspection_id) || typeof p.crimp_id !== "string" || !Array.isArray(p.signal) || p.signal.length !== 500 || !p.signal.every(Number.isFinite) || !Number.isFinite(p.confidence) || !p.probabilities || !LABELS.every(l => Number.isFinite(p.probabilities[l])))) throw new Error("Invalid stored product data or outdated backend. Install the updated main.py.");
        const stored = Object.create(null) as Record<string, ReviewDecision>;
        for (const p of items) if (p.human_decision) stored[p.crimp_id] = p.human_decision === "OK" ? "Reviewed OK" : "Reviewed NOK";
        setDecisions(stored);
        setResult(payload);
        setHealth("online");
    }
    async function loadHistory() {
        setHistoryLoading(true); setHistoryError("");
        try {
            const response = await fetch(`${API}/batches`, { cache: "no-store" });
            if (!response.ok) throw new Error(`History request failed (HTTP ${response.status}).`);
            const data = await response.json();
            setHistory(data.batches);
        } catch (e) { setHistoryError(e instanceof Error ? e.message : "History unavailable."); }
        finally { setHistoryLoading(false); }
    }
    async function deleteHistory(batchId?: string) {
        if (deletingHistory || historyLoading || loading || savingReview) return;
        const message = batchId
            ? "Permanently delete this batch, its inspections and operator feedback?"
            : "Permanently delete ALL stored batches, inspections and operator feedback, including those not shown?";
        if (!window.confirm(message)) return;
        setDeletingHistory(true); setHistoryError("");
        try {
            const url = batchId ? `${API}/batches/${encodeURIComponent(batchId)}` : `${API}/history?confirm=true`;
            const response = await fetch(url, { method: "DELETE" });
            const payload = await response.json().catch(() => null);
            if (!response.ok) throw new Error(typeof payload?.detail === "string" ? payload.detail : `Deletion failed (HTTP ${response.status}).`);
            if (!batchId || result?.batch_id === batchId) {
                setResult(null); setSelected(null); setDecisions({}); setReviewThreshold("");
                setFile(null); if (fileInput.current) fileInput.current.value = "";
            }
            setHistory(previous => batchId ? previous.filter(b => b.batch_id !== batchId) : []);
            await loadHistory();
        } catch (e) { setHistoryError(e instanceof Error ? e.message : "Deletion failed."); }
        finally { setDeletingHistory(false); }
    }
    async function restoreBatch(batchId: string) {
        setLoading(true); setHistoryError("");
        try {
            const response = await fetch(`${API}/batches/${encodeURIComponent(batchId)}`, { cache: "no-store" });
            if (!response.ok) throw new Error(`Unable to open batch (HTTP ${response.status}).`);
            applyBatch(await response.json());
            setFile(null); if (fileInput.current) fileInput.current.value = "";
            setReviewThreshold(""); setError(""); changeView("overview");
        } catch (e) { setHistoryError(e instanceof Error ? e.message : "Unable to open batch."); }
        finally { setLoading(false); }
    }
    const filtered = useMemo(() => {
        const threshold = confidence === "" ? null : Number(confidence);
        const rows = products.filter(p => p.crimp_id.toLowerCase().includes(search.trim().toLowerCase()) && (defect === "all" || p.prediction === defect) && (threshold === null || p.confidence <= threshold));
        return rows.sort((a, b) => sort === "confidence-asc" ? a.confidence - b.confidence : sort === "confidence-desc" ? b.confidence - a.confidence : a.crimp_id.localeCompare(b.crimp_id, undefined, { numeric: true }));
    }, [products, search, defect, confidence, sort]);
    const pageCount = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
    const currentPage = Math.min(page, pageCount);
    const visible = filtered.slice((currentPage - 1) * PAGE_SIZE, currentPage * PAGE_SIZE);
    function changeView(next: View) { if (next === "history") void loadHistory(); setSort(next === "review" ? "confidence-asc" : "id"); setView(next); setSelected(null); setSearch(""); setDefect("all"); setConfidence(""); setPage(1); }
    function clear() { setDecisions({}); setReviewThreshold(""); setFile(null); setResult(null); setSelected(null); setError(""); changeView("overview"); if (fileInput.current)
        fileInput.current.value = ""; }
    async function analyze() {
        if (!file || loading)
            return;
        setLoading(true);
        setDecisions({});
        setError("");
        setResult(null);
        setSelected(null);
        changeView("overview");
        try {
            const data = new FormData();
            data.append("file", file);
            const response = await fetch(`${API}/predict/batch`, { method: "POST", body: data });
            const payload = await response.json().catch(() => null);
            if (!response.ok)
                throw new Error(typeof payload?.detail === "string" ? payload.detail : `Inspection failed (HTTP ${response.status}).`);
            if (!payload || !Number.isFinite(payload.total) || payload.total < 1 || !Array.isArray(payload.normal_products) || !Array.isArray(payload.defective_products) || !payload.distribution)
                throw new Error("Unexpected backend response. Check the batch API version.");
            applyBatch(payload as BatchResult);
        }
        catch (e) {
            setError(e instanceof Error ? e.message : "Inspection failed.");
            if (e instanceof TypeError)
                setHealth("offline");
        }
        finally {
            setLoading(false);
        }
    }
    function inspect(p: Product) { setSelected(p); window.requestAnimationFrame(() => detailRef.current?.scrollIntoView({ behavior: "smooth", block: "start" })); }
    return <div className="min-h-screen bg-[#f3f6fa] text-slate-900">
    <aside className="fixed inset-y-0 left-0 z-20 hidden w-64 flex-col bg-[#101c2c] text-white md:flex">
      <div className="flex items-center gap-3 border-b border-white/10 px-5 py-6">
                <div className="rounded-lg bg-cyan-700 p-2.5">
                    <Factory size={25}/>
                </div>
                <div>
                    <div className="text-xl font-bold tracking-tight">CrimpIQ<span className="text-cyan-400">.</span></div>
                    <div className="text-[11px] text-slate-400">Industrial Intelligence</div>
                </div>
            </div>
      <nav className="flex-1 space-y-1 px-3 py-6">
                <p className="mb-3 px-3 text-[10px] font-semibold tracking-[0.18em] text-slate-400">QUALITY CONTROL</p>
                {navigation.map(item => <button key={item.id} onClick={() => changeView(item.id)} disabled={loading || savingReview || deletingHistory || (!result && item.id !== "overview" && item.id !== "history")} className={`flex w-full items-center gap-3 rounded-lg px-3 py-3 text-left text-sm transition disabled:opacity-35 ${view === item.id ? "bg-[#20384b] font-semibold text-cyan-100" : "text-slate-300 hover:bg-white/5"}`}>
                    <item.icon size={18}/>
                    {item.label}
                </button>)}
            </nav>

    </aside>
    <main className="min-h-screen md:ml-64">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white px-5 py-4 sm:px-8">
                <div>
                    <p className="text-xs text-slate-500">Quality management / {navigation.find(n => n.id === view)?.label}</p>
                    <h1 className="mt-1 text-sm font-semibold">Automotive crimping inspection</h1>
                </div>
                <div className="flex items-center gap-2 rounded-lg border border-slate-200 px-3 py-2 text-xs font-medium">
                    <Server size={15}/>
                    <span className={`h-2 w-2 rounded-full ${health === "online" ? "bg-emerald-500" : health === "offline" ? "bg-red-500" : "bg-slate-400"}`}/>
                    {health === "online" ? "API connected" : health === "offline" ? "API unavailable" : "Checking API"}
                </div>
            </header>
      <nav className="flex flex-wrap gap-2 border-b bg-white p-3 md:hidden">
                {navigation.map(n => <button key={n.id} onClick={() => changeView(n.id)} disabled={loading || savingReview || deletingHistory || (!result && n.id !== "overview" && n.id !== "history")} className={`rounded-md px-3 py-2 text-xs disabled:opacity-40 ${view === n.id ? "bg-cyan-700 text-white" : "bg-slate-100"}`}>
                    {n.label}
                </button>)}
            </nav>
      <div className="mx-auto max-w-[1600px] space-y-6 p-4 sm:p-8">
        <div>
                    <div className="text-xs font-semibold uppercase tracking-widest text-cyan-700">Quality inspection workspace</div>
                    <h2 className="mt-2 text-3xl font-bold tracking-tight">
                        {view === "overview" ? "Production quality" : navigation.find(n => n.id === view)?.label}
                    </h2>
                    <p className="mt-2 text-sm text-slate-500">Batch classification of crimp force sensor data.</p>
                </div>
        {view === "overview" && <>
          <section className={`${panel} p-5 sm:p-6`}>
                        <div className="flex items-center gap-2">
                            <FileUp size={20} className="text-cyan-700"/>
                            <h2 className="font-semibold">Production dataset</h2>
                        </div>
                        <p className="mt-1 text-sm text-slate-500">CSV with CrimpID and f0–f499. Optional actual_class_id for evaluation.</p>
                        <input ref={fileInput} type="file" accept=".csv,text/csv" disabled={loading || savingReview} onChange={e => { setFile(e.currentTarget.files?.[0] ?? null); setDecisions({}); setReviewThreshold(""); setResult(null); setSelected(null); setError(""); setPage(1); setSearch(""); setDefect("all"); setConfidence(""); }} className="mt-5 block w-full cursor-pointer rounded-lg border border-dashed border-slate-300 bg-slate-50 p-5 text-sm file:mr-4 file:rounded-md file:border-0 file:bg-cyan-700 file:px-4 file:py-2 file:font-semibold file:text-white disabled:opacity-50"/>
                        {file && <p className="mt-3 break-all text-xs text-slate-500">{file.name} · {(file.size / 1024).toFixed(1)} KB</p>}
                        <div className="mt-4 flex flex-wrap gap-2">
                            <button className={primary} disabled={!file || loading || savingReview} onClick={analyze}>
                                {loading ? <LoaderCircle size={17} className="animate-spin"/> : <Activity size={17}/>}
                                {loading ? "Running inspection…" : "Run batch inspection"}
                            </button>
                            <button className={secondary} disabled={(!file && !result) || loading || savingReview} onClick={clear}>Clear dataset</button>
                        </div>
                        {error && <div role="alert" className="mt-4 rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-700">
                            {error}
                        </div>}
                    </section>
          {result ? <>
                        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                            {[{ label: "Total products", value: result.total, tone: "text-slate-900", icon: Layers }, { label: "Predicted normal", value: result.normal_count, tone: "text-emerald-700", icon: CheckCircle }, { label: "Predicted defective", value: result.defective_count, tone: "text-red-700", icon: AlertTriangle }, { label: "Predicted defect rate", value: `${result.defect_rate.toFixed(2)}%`, tone: "text-red-700", icon: Activity }].map(k => <div key={k.label} className={`${panel} p-5`}>
                                <div className="flex items-center justify-between gap-2 text-sm text-slate-500">
                                    {k.label}
                                    <k.icon size={19}/>
                                </div>
                                <p className={`mt-3 text-3xl font-bold tracking-tight tabular-nums ${k.tone}`}>
                                    {k.value}
                                </p>
                            </div>)}
                        </div>
                        <div className="grid gap-5 xl:grid-cols-3">
                            <div className="xl:col-span-2">
                                <Distribution result={result}/>
                            </div>
                            <section className={`${panel} p-5 sm:p-6`}>
                                <h2 className="font-semibold">Batch performance</h2>
                                <dl className="mt-5 space-y-4 text-sm">
                                    <div>
                                        <dt className="text-xs text-slate-500">Model inference time</dt>
                                        <dd className="mt-1 text-xl font-bold tabular-nums">{result.latency_ms === null ? "Not recorded" : `${result.latency_ms} ms`}</dd>
                                    </div>
                                    <div>
                                        <dt className="text-xs text-slate-500">Batch time / product</dt>
                                        <dd className="mt-1 font-semibold tabular-nums">{result.avg_latency_ms === null ? "Not recorded" : `${result.avg_latency_ms} ms`}</dd>
                                    </div>
                                    {result.accuracy !== null && <div className="border-t border-slate-100 pt-4">
                                        <dt className="text-xs text-slate-500">Accuracy on uploaded labeled rows ({result.labeled_count})</dt>
                                        <dd className="mt-1 text-xl font-bold tabular-nums">{result.accuracy}%</dd>
                                        <p className="mt-2 text-xs leading-relaxed text-slate-500">Not an independent evaluation if this file includes training samples.</p>
                                    </div>}
                                </dl>
                            </section>
                        </div>
                    </> : <section className={`${panel} flex min-h-40 flex-col items-center justify-center p-6 text-center text-slate-400`}>
                        <Layers size={30}/>
                        <p className="mt-3 text-sm">Inspection results will appear after processing a dataset.</p>
                    </section>}
        </>}
        {result && view === "overview" && <BatchCurves products={allProducts}/>}
        {result && view !== "history" && (<section className={`${panel} p-5 sm:p-6`}>
            <h2 className="flex items-center gap-2 font-semibold"><Activity size={20} className="text-cyan-700"/> Individual force curve</h2>
            <p className="mt-1 text-sm text-slate-500">Select a CrimpID to inspect the actual signal, probabilities and quality decision.</p>
            <label className="mt-4 block text-xs font-medium text-slate-600">
              CrimpID
              <select value={selected?.crimp_id ?? ""} onChange={e => setSelected(products.find(p => p.crimp_id === e.target.value) ?? null)} className="mt-1 block w-full max-w-md rounded-lg border border-slate-200 bg-white p-3 text-sm">
                <option value="">Select a product</option>
                {products.map(p => <option key={p.crimp_id} value={p.crimp_id}>{p.crimp_id} — {p.prediction}</option>)}
              </select>
            </label>
            {!selected && <div className="mt-4 flex min-h-28 items-center justify-center rounded-lg border border-dashed border-slate-200 text-sm text-slate-400">No product selected</div>}
          </section>)}
        <div ref={detailRef}>
                    {selected && view !== "history" && <>
                        <ProductDetail product={selected} close={() => setSelected(null)}/>
                        <ReviewForm key={selected.inspection_id} product={selected} saving={savingReview} onSave={saveReview}/>
                    </>}
                </div>
        {result && (view === "overview" || view === "review") && <section className={`${panel} p-5 sm:p-6`}>
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
                            <h2 className="flex items-center gap-2 font-semibold"><ClipboardCheck size={20} className="text-cyan-700"/> Operator review queue</h2>
                            <p className="mt-1 text-sm text-slate-500">Flag uncertain predictions for manual inspection. No threshold is preset.</p>
                        </div>
            {view === "overview" && <button className={secondary} onClick={() => changeView("review")}>Open review queue</button>}
          </div>
          <div className="mt-5 flex flex-wrap items-end gap-4">
            <label className="block text-xs font-medium text-slate-600">Maximum confidence for review (%)<input type="number" min="0" max="100" step="0.01" value={reviewThreshold} placeholder="Enter threshold" onChange={e => { const v = e.target.value; if (v === "" || (Number.isFinite(Number(v)) && Number(v) >= 0 && Number(v) <= 100)) {
            setReviewThreshold(v);
            setPage(1);
            setSelected(null);
        } }} className="mt-1 block w-52 rounded-lg border border-slate-200 p-2.5 text-sm"/></label>
            {threshold !== null && <>
                            <div className="rounded-lg bg-amber-50 px-4 py-2 text-sm text-amber-800"><strong>
                                {reviewProducts.length}
                            </strong> flagged · <strong>
                                {pendingReview}
                            </strong> pending</div>
                            <button className={secondary} disabled={!reviewProducts.length} onClick={() => exportCSV(reviewProducts, "manual_review.csv", decisions)}><Download size={15}/> Export review queue</button>
                        </>}
          </div>
          <p className="mt-3 text-xs text-slate-500">Choose a threshold using validation data. Confidence scores are uncalibrated. Review decisions are saved in SQLite. Reopen the batch from Inspection History to retrieve them. Model predictions remain unchanged; this is not an automatic product-release system.</p>
        </section>}
        {result && view !== "history" && <section className={`${panel} overflow-hidden`}>
                    <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 p-5">
                        <div>
                            <h2 className="font-semibold">
                                {view === "overview" ? "Inspection results" : navigation.find(n => n.id === view)?.label}
                            </h2>
                            <p className="mt-1 text-xs text-slate-500">{filtered.length} matching products · Select a row to inspect its signal.</p>
                        </div>
                        <div className="flex flex-wrap gap-2">
                            <button className={secondary} disabled={!result.normal_products.length} onClick={() => exportCSV(result.normal_products, "normal_products.csv", decisions)}><Download size={15}/> Normal CSV</button>
                            <button className={secondary} disabled={!result.defective_products.length} onClick={() => exportCSV(result.defective_products, "defective_products.csv", decisions)}><Download size={15}/> Defective CSV</button>
                            <button className={secondary} disabled={!filtered.length} onClick={() => exportCSV(filtered, view === "review" ? "manual_review.csv" : "filtered_products.csv", decisions)}><Download size={15}/> Filtered CSV</button>
                        </div>
                    </div>
          <div className="grid gap-3 border-b border-slate-100 p-5 sm:grid-cols-2 xl:grid-cols-4">
                        <label className="text-xs font-medium text-slate-600">CrimpID<div className="mt-1 flex items-center gap-2 rounded-lg border border-slate-200 px-3">
                            <Search size={16} className="text-slate-400"/>
                            <input value={search} onChange={e => { setSearch(e.target.value); setPage(1); }} placeholder="Search ID" className="w-full min-w-0 py-2.5 text-sm outline-none"/>
                        </div></label>
                        <label className="text-xs font-medium text-slate-600">Predicted class<select value={defect} onChange={e => { setDefect(e.target.value); setPage(1); }} className="mt-1 block w-full rounded-lg border border-slate-200 bg-white p-2.5 text-sm">
                            <option value="all">All classes</option>
                            {LABELS.filter(l => view === "normal" ? l === "OK" : view === "defective" ? l !== "OK" : true).map(l => <option key={l}>
                                {l}
                            </option>)}
                        </select></label>
                        <label className="text-xs font-medium text-slate-600">Confidence at or below (%)<input type="number" min="0" max="100" value={confidence} onChange={e => { const v = e.target.value; if (v === "" || (Number(v) >= 0 && Number(v) <= 100)) {
            setConfidence(v);
            setPage(1);
        } }} placeholder="Any confidence" className="mt-1 block w-full rounded-lg border border-slate-200 p-2.5 text-sm"/></label>
                        <label className="text-xs font-medium text-slate-600">Sort by<select value={sort} onChange={e => { setSort(e.target.value); setPage(1); }} className="mt-1 block w-full rounded-lg border border-slate-200 bg-white p-2.5 text-sm">
                            <option value="id">CrimpID</option>
                            <option value="confidence-asc">Lowest confidence first</option>
                            <option value="confidence-desc">Highest confidence first</option>
                        </select></label>
                    </div>
          <div className="overflow-x-auto">
                        <table className="w-full whitespace-nowrap text-left text-sm">
                            <thead className="bg-slate-50 text-xs font-semibold text-slate-500">
                                <tr>
                                    {["CrimpID", "Predicted class", "Quality", "Confidence", "Ground truth", "Review", "Action"].map(l => <th key={l} className="px-5 py-3">
                                        {l}
                                    </th>)}
                                </tr>
                            </thead>
                            <tbody>
                                {visible.map(p => <tr key={p.crimp_id} className={`border-t border-slate-100 hover:bg-slate-50 ${selected?.crimp_id === p.crimp_id ? "bg-cyan-50" : ""}`}>
                                    <td className="px-5 py-3 font-semibold tabular-nums">
                                        {p.crimp_id}
                                    </td>
                                    <td className="px-5 py-3">
                                        {p.prediction}
                                    </td>
                                    <td className="px-5 py-3">
                                        <QualityBadge product={p}/>
                                    </td>
                                    <td className="px-5 py-3 tabular-nums">{p.confidence.toFixed(2)}%</td>
                                    <td className="px-5 py-3 text-slate-500">
                                        {p.actual_class ?? "—"}
                                    </td>
                                    <td className="px-5 py-3">
                                        {Object.prototype.hasOwnProperty.call(decisions, p.crimp_id) || (threshold !== null && p.confidence <= threshold) ? <span className={`rounded-md px-2 py-1 text-xs font-medium ${Object.prototype.hasOwnProperty.call(decisions, p.crimp_id) ? "bg-slate-100 text-slate-700" : "bg-amber-50 text-amber-800"}`}>
                                            {Object.prototype.hasOwnProperty.call(decisions, p.crimp_id) ? decisions[p.crimp_id] : "Review required"}
                                        </span> : <span className="text-slate-400">—</span>}
                                    </td>
                                    <td className="px-5 py-3">
                                        <button className="font-semibold text-cyan-700 hover:underline" onClick={() => inspect(p)}>Inspect</button>
                                    </td>
                                </tr>)}
                            </tbody>
                        </table>
                        {!visible.length && <p className="p-8 text-center text-sm text-slate-500">
                            {view === "review" && threshold === null ? "Enter a confidence threshold to build the review queue." : "No matching products."}
                        </p>}
                    </div>
          <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 p-4 text-xs text-slate-500">
                        <span>{filtered.length ? (currentPage - 1) * PAGE_SIZE + 1 : 0}–{Math.min(currentPage * PAGE_SIZE, filtered.length)} of {filtered.length} products</span>
                        <div className="flex items-center gap-2">
                            <button className={secondary} disabled={currentPage <= 1} onClick={() => setPage(currentPage - 1)} aria-label="Previous page">
                                <ChevronLeft size={16}/>
                            </button>
                            <span>Page {currentPage} / {pageCount}</span>
                            <button className={secondary} disabled={currentPage >= pageCount} onClick={() => setPage(currentPage + 1)} aria-label="Next page">
                                <ChevronRight size={16}/>
                            </button>
                        </div>
                    </div>
        </section>}

        {view === "history" && <section className={`${panel} p-5 sm:p-6`}>
            <div className="flex flex-wrap items-center justify-between gap-3">
                <div><h2 className="font-semibold">Stored production batches</h2><p className="mt-1 text-sm text-slate-500">Open an earlier batch without running the model again. Latest 100 batches.</p></div>
                <div className="flex flex-wrap gap-2">
                    <button className={secondary} disabled={historyLoading || loading || deletingHistory || savingReview} onClick={loadHistory}>Refresh history</button>
                    <button className={`${secondary} text-red-700`} disabled={historyLoading || loading || deletingHistory || savingReview || !history.length} onClick={() => deleteHistory()}>Clear all history</button>
                </div>
            </div>
            {historyError && <p role="alert" className="mt-4 text-sm text-red-700">{historyError}</p>}
            {historyLoading ? <p className="mt-5 text-sm text-slate-500">Loading history…</p> : <div className="mt-5 overflow-x-auto">
                <table className="w-full whitespace-nowrap text-left text-sm">
                    <thead className="bg-slate-50 text-xs text-slate-500"><tr>{["Dataset / Batch", "Created (UTC)", "Products", "Predicted OK", "Predicted NOK", "Reviewed", "Action"].map(h => <th key={h} className="p-3">{h}</th>)}</tr></thead>
                    <tbody>{history.map(b => <tr key={b.batch_id} className="border-t border-slate-100">
                        <td className="p-3"><div className="font-semibold">{b.filename ?? "Earlier batch"}</div><div className="mt-1 text-xs text-slate-500" title={b.batch_id}>{b.batch_id.slice(0, 12)}</div></td>
                        <td className="p-3">{b.created_at}</td><td className="p-3">{b.total}</td><td className="p-3 text-emerald-700">{b.normal_count}</td><td className="p-3 text-red-700">{b.defective_count}</td><td className="p-3">{b.reviewed_count}</td>
                        <td className="p-3"><div className="flex gap-2"><button disabled={loading || deletingHistory || savingReview} className={secondary} onClick={() => restoreBatch(b.batch_id)}>{loading ? "Opening…" : "Open batch"}</button><button disabled={loading || deletingHistory || savingReview} className={`${secondary} text-red-700`} onClick={() => deleteHistory(b.batch_id)}>Delete batch</button></div></td>
                    </tr>)}</tbody>
                </table>
                {!history.length && <p className="p-6 text-center text-sm text-slate-500">No saved batches.</p>}
            </div>}
        </section>}
        <footer className="flex flex-wrap justify-between gap-2 border-t border-slate-200 py-4 text-xs text-slate-500">
                    <span>CrimpIQ · Industrial quality intelligence</span>
                    <span>Decision-support prototype</span>
                </footer>
      </div>
    </main>
  </div>;
}
