import { useState } from "react";
import type { ChunkItem, Timings } from "../types";
import { BookIcon, BookmarkIcon, CheckIcon, ChevronIcon, CopyIcon } from "./Icons";

interface SourceListProps {
  chunks: ChunkItem[];
  timings?: Timings;
  debugMode: boolean;
  expanded: boolean;
  highlightedCitation: string | null;
  bookmarkedIds: Set<string>;
  onToggleBookmark: (chunk: ChunkItem) => void;
  onToggle: () => void;
}

export function SourceList({
  chunks,
  timings,
  debugMode,
  expanded,
  highlightedCitation,
  bookmarkedIds,
  onToggleBookmark,
  onToggle,
}: SourceListProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  if (!chunks.length) {
    return null;
  }

  const handleCopy = async (chunk: ChunkItem) => {
    const text = `${chunk.citation_label}\n${chunk.content}`;
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(chunk.chunk_id);
      window.setTimeout(() => setCopiedId(null), 1600);
    } catch {
      setCopiedId(null);
    }
  };

  return (
    <div className="sources-box">
      <button type="button" className="sources-toggle" onClick={onToggle}>
        <span className="sources-toggle-left">
          <BookIcon className="icon-sm" />
          <span>Виж цитирания нормативен текст ({chunks.length})</span>
        </span>
        <ChevronIcon className={`icon-sm chevron ${expanded ? "open" : ""}`} />
      </button>

      {expanded && (
        <div className="sources-content">
          {debugMode && timings && (
            <div className="telemetry-bar">
              <span>Hybrid (BM25 + FAISS): {timings.retrieval_ms.toFixed(1)} ms</span>
              <span>Cross-Encoder: {timings.rerank_ms.toFixed(1)} ms</span>
              <span>LLM: {timings.generation_ms.toFixed(1)} ms</span>
            </div>
          )}

          {chunks.map((chunk) => {
            const isHighlighted =
              highlightedCitation !== null && chunk.citation_label === highlightedCitation;
            const isBookmarked = bookmarkedIds.has(chunk.chunk_id);
            const hierarchy = [chunk.chapter, chunk.section].filter(Boolean).join(" / ");

            return (
              <article
                key={chunk.chunk_id}
                className={`source-card ${isHighlighted ? "highlighted" : ""}`}
              >
                <div className="source-card-header">
                  <div>
                    <div className="source-title">
                      {chunk.citation_label || chunk.chunk_id}
                    </div>
                    {hierarchy && <div className="source-hierarchy">{hierarchy}</div>}
                  </div>
                  <div className="source-actions">
                    <button
                      type="button"
                      className={`copy-btn ${isBookmarked ? "saved" : ""}`}
                      onClick={() => onToggleBookmark(chunk)}
                      title={isBookmarked ? "Премахни от запазените" : "Запази разпоредбата"}
                    >
                      <BookmarkIcon className="icon-xs" />
                      <span>{isBookmarked ? "Запазено" : "Запази"}</span>
                    </button>
                    <button
                      type="button"
                      className="copy-btn"
                      onClick={() => void handleCopy(chunk)}
                      title="Копирай нормативния текст"
                    >
                      {copiedId === chunk.chunk_id ? (
                        <>
                          <CheckIcon className="icon-xs" />
                          <span>Копирано</span>
                        </>
                      ) : (
                        <>
                          <CopyIcon className="icon-xs" />
                          <span>Копирай</span>
                        </>
                      )}
                    </button>
                  </div>
                </div>

                <p className="source-text">{chunk.content}</p>

                {debugMode && (
                  <div className="debug-pills">
                    <span className="debug-pill">{chunk.chunk_id}</span>
                    {chunk.bm25_rank !== null && (
                      <span className="debug-pill">
                        BM25 #{chunk.bm25_rank}
                        {chunk.bm25_score !== null ? ` (${chunk.bm25_score.toFixed(2)})` : ""}
                      </span>
                    )}
                    {chunk.dense_rank !== null && (
                      <span className="debug-pill">
                        FAISS #{chunk.dense_rank}
                        {chunk.dense_score !== null ? ` (${chunk.dense_score.toFixed(3)})` : ""}
                      </span>
                    )}
                    {chunk.rrf_score !== null && (
                      <span className="debug-pill">RRF {chunk.rrf_score.toFixed(4)}</span>
                    )}
                    {chunk.rerank_score !== null && (
                      <span className="debug-pill accent">
                        Rerank {chunk.rerank_score.toFixed(3)}
                      </span>
                    )}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
