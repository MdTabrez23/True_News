import { useEffect, useMemo, useState } from "react";

type PredictResponse = {
  prediction: string;
  confidence: number;
  raw_label: number;
  model: string;
  evidence_terms: string[];
};

type FederatedRound = {
  round: number;
  clientUpdates: {
    client: string;
    accuracy: number;
    loss: number;
  }[];
  globalAccuracy: number;
};

type LiveArticle = {
  title: string;
  summary: string;
  source: string;
  published: string;
  link: string;
  prediction: string;
  confidence: number;
  evidence_terms: string[];
};

const sampleFederatedData: FederatedRound[] = [
  {
    round: 1,
    clientUpdates: [
      { client: "political", accuracy: 0.8, loss: 0.52 },
      { client: "health", accuracy: 0.78, loss: 0.56 },
      { client: "finance", accuracy: 0.82, loss: 0.49 },
    ],
    globalAccuracy: 0.8,
  },
  {
    round: 2,
    clientUpdates: [
      { client: "political", accuracy: 0.82, loss: 0.47 },
      { client: "health", accuracy: 0.79, loss: 0.52 },
      { client: "finance", accuracy: 0.84, loss: 0.44 },
    ],
    globalAccuracy: 0.82,
  },
  {
    round: 3,
    clientUpdates: [
      { client: "political", accuracy: 0.84, loss: 0.45 },
      { client: "health", accuracy: 0.82, loss: 0.5 },
      { client: "finance", accuracy: 0.85, loss: 0.42 },
    ],
    globalAccuracy: 0.84,
  },
  {
    round: 4,
    clientUpdates: [
      { client: "political", accuracy: 0.85, loss: 0.42 },
      { client: "health", accuracy: 0.83, loss: 0.48 },
      { client: "finance", accuracy: 0.86, loss: 0.4 },
    ],
    globalAccuracy: 0.85,
  },
];

const BACKEND_URL = import.meta.env.VITE_BACKEND_URL ?? "http://localhost:8000";

function App() {
  const [article, setArticle] = useState("");
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [visualization, setVisualization] =
    useState<FederatedRound[]>(sampleFederatedData);
  const [liveArticles, setLiveArticles] = useState<LiveArticle[]>([]);
  const [newsLoading, setNewsLoading] = useState(false);
  const [lastUpdated, setLastUpdated] = useState<string | null>(null);

  const confidencePercent = useMemo(
    () => Math.round((prediction?.confidence ?? 0) * 100),
    [prediction],
  );

  const handlePredict = async () => {
    setError(null);
    setPrediction(null);
    setLoading(true);

    try {
      const response = await fetch(`${BACKEND_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: article }),
      });

      if (!response.ok) {
        const body = await response.text();
        throw new Error(body || "Prediction request failed");
      }

      const data = (await response.json()) as PredictResponse;
      setPrediction(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const fetchLiveNews = async () => {
    setNewsLoading(true);
    try {
      const response = await fetch(`${BACKEND_URL}/live-news`);
      if (!response.ok) {
        throw new Error("Failed to load live news feed.");
      }

      const payload = await response.json();
      setLiveArticles(payload.articles ?? []);
      setLastUpdated(payload.updated_at ?? null);
    } catch (err) {
      console.error(err);
    } finally {
      setNewsLoading(false);
    }
  };

  useEffect(() => {
    fetchLiveNews();
    const interval = window.setInterval(fetchLiveNews, 15000);
    return () => window.clearInterval(interval);
  }, []);

  return (
    <div className="min-h-screen bg-[#f4f8f7] px-4 py-5 text-slate-950 sm:px-8">
      <div className="mx-auto max-w-7xl space-y-5">
        <header className="flex flex-col gap-4 rounded-3xl bg-white/70 px-1 py-3 md:flex-row md:items-end md:justify-between">
          <div>
            <p className="text-sm font-semibold uppercase tracking-[0.28em] text-teal-700">
              True News
            </p>
            <h1 className="mt-2 text-3xl font-semibold text-slate-950 sm:text-4xl">
              Fast article verification
            </h1>
            <p className="mt-2 max-w-2xl text-slate-600">
              Check an article, review confidence, and scan a small live feed.
            </p>
          </div>
          <div className="rounded-full border border-slate-200 bg-white px-4 py-2 text-sm text-slate-600 shadow-sm">
            Backend: <span className="font-medium text-slate-950">{BACKEND_URL}</span>
          </div>
        </header>

        <section className="grid gap-5 lg:grid-cols-[1.15fr_0.85fr]">
          <div className="rounded-3xl border border-slate-200 bg-white p-5 shadow-sm shadow-slate-200/60">
            <div className="flex items-center justify-between gap-4">
              <div>
                <h2 className="text-xl font-semibold">Article</h2>
                <p className="mt-1 text-sm text-slate-500">
                  Paste text and run a truth check.
                </p>
              </div>
              <button
                type="button"
                onClick={handlePredict}
                disabled={loading || !article.trim()}
                className="rounded-xl bg-teal-700 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-teal-800 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-500"
              >
                {loading ? "Checking..." : "Check"}
              </button>
            </div>

            <textarea
              value={article}
              onChange={(event) => setArticle(event.target.value)}
              rows={11}
              placeholder="Paste a news article here..."
              className="mt-4 w-full resize-y rounded-2xl border border-slate-200 bg-slate-50/80 px-4 py-4 text-slate-900 outline-none transition placeholder:text-slate-400 focus:border-teal-500 focus:bg-white focus:ring-4 focus:ring-teal-100"
            />
            {error ? <p className="mt-3 text-sm text-red-500">{error}</p> : null}
          </div>

          <div className="rounded-3xl border border-slate-200 bg-white p-5 shadow-sm shadow-slate-200/60">
            <div className="flex items-start justify-between gap-4">
              <div>
                <h2 className="text-xl font-semibold">Result</h2>
                <p className="mt-1 text-sm text-slate-500">
                  Model label and confidence.
                </p>
              </div>
              <span className="rounded-full bg-teal-50 px-3 py-1 text-sm font-medium text-teal-700">
                {confidencePercent}%
              </span>
            </div>

            <div className="mt-5 rounded-2xl bg-slate-950 p-5 text-white">
              <p className="text-xs font-semibold uppercase tracking-[0.24em] text-teal-200">
                Verification
              </p>
              <p className="mt-3 text-3xl font-semibold">
                {prediction?.prediction ?? "No result yet"}
              </p>
            </div>

            <div className="mt-4 h-2 overflow-hidden rounded-full bg-slate-100">
              <div
                className="h-2 rounded-full bg-teal-500"
                style={{ width: `${confidencePercent}%` }}
              />
            </div>

            <div className="mt-5">
              <p className="text-sm font-semibold text-slate-700">Evidence terms</p>
              <div className="mt-3 flex flex-wrap gap-2">
                {prediction?.evidence_terms.length ? (
                  prediction.evidence_terms.map((term) => (
                    <span
                      key={term}
                      className="rounded-full bg-slate-100 px-3 py-1 text-sm text-slate-700"
                    >
                      {term}
                    </span>
                  ))
                ) : (
                  <p className="text-sm text-slate-500">No terms yet.</p>
                )}
              </div>
            </div>
          </div>
        </section>

        <section className="rounded-3xl border border-slate-200 bg-white p-5 shadow-sm shadow-slate-200/60">
          <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
            <div>
              <h2 className="text-xl font-semibold">Live news</h2>
              <p className="mt-1 text-sm text-slate-500">
                Six recent headlines checked by the model.
              </p>
              <p className="mt-1 text-xs text-slate-400">
                Last updated: {lastUpdated ?? "Loading..."}
              </p>
            </div>
            <button
              type="button"
              onClick={fetchLiveNews}
              className="rounded-xl border border-slate-200 px-4 py-2 text-sm font-semibold text-slate-700 transition hover:border-teal-500 hover:bg-teal-50 hover:text-teal-700"
            >
              Refresh
            </button>
          </div>

          <div className="mt-5 grid gap-3 lg:grid-cols-2">
            {newsLoading ? (
              <div className="rounded-2xl bg-slate-50 p-4 text-sm text-slate-500">
                Loading live news...
              </div>
            ) : liveArticles.length ? (
              liveArticles.slice(0, 6).map((article) => (
                <a
                  key={`${article.title}-${article.link}`}
                  href={article.link}
                  target="_blank"
                  rel="noreferrer"
                  className="rounded-2xl border border-slate-200 p-4 transition hover:border-teal-400 hover:bg-teal-50/40"
                >
                  <div className="flex items-start justify-between gap-4">
                    <div>
                      <h3 className="font-semibold leading-snug text-slate-950">
                        {article.title}
                      </h3>
                      <p className="mt-1 text-xs uppercase tracking-[0.16em] text-slate-400">
                        {article.source}
                      </p>
                    </div>
                    <span className="shrink-0 rounded-full bg-slate-950 px-2.5 py-1 text-xs font-semibold text-white">
                      {Math.round(article.confidence * 100)}%
                    </span>
                  </div>
                  <p className="mt-3 line-clamp-2 text-sm leading-6 text-slate-600">
                    {article.summary}
                  </p>
                  <div className="mt-3 flex flex-wrap gap-2">
                    <span className="rounded-full bg-teal-100 px-2.5 py-1 text-xs font-medium text-teal-800">
                      {article.prediction}
                    </span>
                    {article.evidence_terms.slice(0, 3).map((term) => (
                      <span
                        key={term}
                        className="rounded-full bg-slate-100 px-2.5 py-1 text-xs text-slate-600"
                      >
                        {term}
                      </span>
                    ))}
                  </div>
                </a>
              ))
            ) : (
              <div className="rounded-2xl bg-slate-50 p-4 text-sm text-slate-500">
                No live articles available yet.
              </div>
            )}
          </div>
        </section>

        <section className="rounded-3xl border border-slate-200 bg-white p-5 shadow-sm shadow-slate-200/60">
          <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
            <div>
              <h2 className="text-xl font-semibold">Federated rounds</h2>
              <p className="mt-1 text-sm text-slate-500">
                Demo client progress across private training rounds.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setVisualization(sampleFederatedData)}
              className="rounded-xl bg-slate-950 px-4 py-2 text-sm font-semibold text-white transition hover:bg-teal-700"
            >
              Load demo
            </button>
          </div>

          <div className="mt-5 grid gap-3 lg:grid-cols-2">
            {visualization.map((round) => (
              <div key={round.round} className="rounded-2xl bg-slate-50 p-4">
                <div className="flex items-center justify-between">
                  <p className="font-semibold">Round {round.round}</p>
                  <p className="text-sm font-medium text-teal-700">
                    {Math.round(round.globalAccuracy * 100)}% global
                  </p>
                </div>
                <div className="mt-4 space-y-3">
                  {round.clientUpdates.map((update) => (
                    <div key={update.client}>
                      <div className="flex items-center justify-between text-sm text-slate-600">
                        <span>{update.client}</span>
                        <span>{Math.round(update.accuracy * 100)}%</span>
                      </div>
                      <div className="mt-1 h-2 rounded-full bg-white">
                        <div
                          className="h-2 rounded-full bg-teal-500"
                          style={{
                            width: `${Math.round(update.accuracy * 100)}%`,
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}

export default App;
