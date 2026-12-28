import { api } from "../api";
import { ErrorBox, Loading, PageHead, QueryBar, RichText, Usage, useRequest } from "../components/ui.jsx";

export default function AskPage() {
  const { data, busy, error, run } = useRequest((q, cfg) => api.ask(q, { ...cfg, k: 6 }));
  const c = data?.citations;
  return (
    <>
      <PageHead title="Hỏi về thị trường việc làm">
        Câu trả lời được rút ra từ các tin tuyển dụng, kèm nguồn để bạn kiểm tra lại.
      </PageHead>
      <QueryBar
        label="Câu hỏi" placeholder="Bạn muốn biết điều gì?" action="Hỏi" busy={busy} onSubmit={run}
        suggestions={["Những job nào yêu cầu Kubernetes?", "Job backend thường cần kỹ năng gì?"]}
      />
      <ErrorBox>{error}</ErrorBox>
      {busy && <Loading label="Đang đọc tin tuyển dụng và soạn câu trả lời..." rows={1} />}
      {!busy && data && (
        <div className={data.sources.length ? "split answer-split" : ""}>
          <article className="panel">
            <h2>Trả lời</h2>
            <RichText text={data.answer} sources={data.sources} />
            {(c.invalid.length > 0 || c.uncited_sentences.length > 0) && (
              <p className="notice">
                {c.uncited_sentences.length > 0 && `${c.uncited_sentences.length} câu không có trích dẫn. `}
                {c.invalid.length > 0 && `${c.invalid.length} trích dẫn không hợp lệ. `}
                Bạn nên đối chiếu với tin gốc.
              </p>
            )}
            <Usage u={data.usage} />
          </article>
          {data.sources.length > 0 && (
            <aside>
              <h2>Nguồn</h2>
              <ol className="sources">
                {data.sources.map((s) => (
                  <li key={s.ref}>
                    {s.url ? <a href={s.url} target="_blank" rel="noreferrer">{s.title}</a> : <b>{s.title}</b>}
                    <span>{s.company}</span>
                  </li>
                ))}
              </ol>
            </aside>
          )}
        </div>
      )}
    </>
  );
}
