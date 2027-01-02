import { useState } from "react";
import type { SavedProvision } from "../types";
import { BookmarkIcon, CheckIcon, CloseIcon, CopyIcon, TrashIcon } from "./Icons";

interface BookmarksModalProps {
  bookmarks: SavedProvision[];
  onRemove: (chunkId: string) => void;
  onClose: () => void;
}

export function BookmarksModal({ bookmarks, onRemove, onClose }: BookmarksModalProps) {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const handleCopy = async (item: SavedProvision) => {
    try {
      await navigator.clipboard.writeText(`${item.citation_label}\n${item.content}`);
      setCopiedId(item.chunk_id);
      window.setTimeout(() => setCopiedId(null), 1600);
    } catch {
      setCopiedId(null);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-card modal-wide"
        role="dialog"
        aria-modal="true"
        aria-labelledby="bookmarks-modal-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <div>
            <h2 id="bookmarks-modal-title" className="modal-title">
              Запазени разпоредби ({bookmarks.length})
            </h2>
            <p className="modal-subtitle">
              Вашите отметки към важни членове и алинеи от правилниците на СУ и ФМИ.
            </p>
          </div>
          <button type="button" className="modal-close" onClick={onClose} aria-label="Затвори">
            <CloseIcon className="icon-md" />
          </button>
        </div>

        <div className="modal-body">
          {bookmarks.length === 0 ? (
            <div className="empty-state-box">
              <BookmarkIcon className="icon-lg" />
              <div className="empty-state-title">Нямате запазени разпоредби</div>
              <p className="empty-state-copy">
                Натиснете бутона „Запази“ върху цитиран член в отговора, за да го имате под ръка
                по всяко време.
              </p>
            </div>
          ) : (
            <div className="settings-stack">
              {bookmarks.map((item) => (
                <article key={item.chunk_id} className="source-card">
                  <div className="source-card-header">
                    <div>
                      <div className="source-title">{item.citation_label}</div>
                      {item.chapter && <div className="source-hierarchy">{item.chapter}</div>}
                    </div>
                    <div className="source-actions">
                      <button
                        type="button"
                        className="copy-btn"
                        onClick={() => void handleCopy(item)}
                      >
                        {copiedId === item.chunk_id ? (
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
                      <button
                        type="button"
                        className="copy-btn danger"
                        onClick={() => onRemove(item.chunk_id)}
                        title="Премахни от запазените"
                      >
                        <TrashIcon className="icon-xs" />
                      </button>
                    </div>
                  </div>
                  <p className="source-text">{item.content}</p>
                </article>
              ))}
            </div>
          )}
        </div>

        <div className="modal-footer">
          <button type="button" className="btn-primary" onClick={onClose}>
            Затвори
          </button>
        </div>
      </div>
    </div>
  );
}
