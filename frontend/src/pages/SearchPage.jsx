import { api } from "../api";
import { ErrorBox, Icon, Loading, PageHead, QueryBar, useRequest } from "../components/ui.jsx";

function JobCard({ job, onMatch }) {
  const chunks = job.chunks.filter((c) => c.section !== "title"); // chunk title chi lap lai tieu de
  return (
    <article className="job">
      <div className="job-main">
        <h2>{job.title}</h2>
        <p className="job-company">{job.company}</p>
        <p className="job-meta">
          {job.location && <span><Icon name="pin" size={16} /> {job.location}</span>}
          {job.remote && <span className="chip accent">Từ xa</span>}
          {job.seniority && <span className="chip">{job.seniority}</span>}
        </p>
        {chunks[0] && <p className="job-snippet">{chunks[0].text}</p>}
        {job.tags?.length > 0 && (
          <div className="chips">
            {[...new Set(job.tags)].slice(0, 6).map((t) => <span key={t} className="chip">{t}</span>)}
          </div>
        )}
        {chunks.length > 0 && (
          <details className="more">
            <summary>Xem đoạn trích từ tin</summary>
            {chunks.map((c) => (
              <div key={c.id} className="excerpt"><b>{c.section}</b><p>{c.text}</p></div>
            ))}
          </details>
        )}
      </div>
      <div className="job-actions">
        <button className="btn primary" onClick={() => onMatch(job)}>Chấm với CV</button>
        {job.url && (
          <a className="btn" href={job.url} target="_blank" rel="noreferrer">Mở tin <Icon name="out" size={16} /></a>
        )}
        <small>Nguồn: {job.source}</small>
      </div>
    </article>
  );
}

export default function SearchPage({ onMatch }) {
  const { data, busy, error, run } = useRequest((q, cfg) => api.search(q, { k: 10, ...cfg }));
  return (
    <>
      <PageHead title="Tìm công việc hợp với bạn">
        Mô tả vị trí hoặc kỹ năng bằng lời của bạn, rồi chấm từng tin với CV.
      </PageHead>
      <QueryBar
        label="Tìm việc" placeholder="Vị trí, kỹ năng, công nghệ..." action="Tìm việc" busy={busy} onSubmit={run}
        suggestions={["Python backend", "Machine learning engineer", "Frontend React"]}
      />
      <ErrorBox>{error}</ErrorBox>
      {busy && <Loading label="Đang tìm việc..." />}
      {!busy && data && (data.hits.length ? (
        <>
          <p className="count">{data.hits.length} việc làm liên quan nhất</p>
          <div className="jobs">
            {data.hits.map((h) => <JobCard key={h.job_id} job={h} onMatch={onMatch} />)}
          </div>
        </>
      ) : (
        <div className="empty">
          <Icon name="search" size={32} />
          <h2>Không tìm thấy việc phù hợp</h2>
          <p>Thử từ khóa ngắn hơn, dùng tiếng Anh, hoặc tắt bộ lọc làm từ xa.</p>
        </div>
      ))}
    </>
  );
}
