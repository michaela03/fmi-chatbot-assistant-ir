import { useState } from "react";
import type { ApiStatus, AppSettings } from "../types";
import { CloseIcon, MoonIcon, SunIcon } from "./Icons";

interface SettingsModalProps {
  settings: AppSettings;
  defaultSettings: AppSettings;
  status: ApiStatus | null;
  onUpdate: (next: AppSettings) => void;
  onClearAllData: () => void;
  onClose: () => void;
}

type TabKey = "retrieval" | "appearance" | "system";

export function SettingsModal({
  settings,
  defaultSettings,
  status,
  onUpdate,
  onClearAllData,
  onClose,
}: SettingsModalProps) {
  const [activeTab, setActiveTab] = useState<TabKey>("retrieval");

  const patch = (partial: Partial<AppSettings>) => {
    onUpdate({ ...settings, ...partial });
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-card modal-wide"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-modal-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <div>
            <h2 id="settings-modal-title" className="modal-title">
              Настройки на асистента
            </h2>
            <p className="modal-subtitle">
              Конфигурирайте параметрите на Hybrid RAG търсенето, изгледа и диагностиката.
            </p>
          </div>
          <button type="button" className="modal-close" onClick={onClose} aria-label="Затвори">
            <CloseIcon className="icon-md" />
          </button>
        </div>

        <div className="modal-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "retrieval"}
            className={`modal-tab ${activeTab === "retrieval" ? "active" : ""}`}
            onClick={() => setActiveTab("retrieval")}
          >
            Търсене и RAG
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "appearance"}
            className={`modal-tab ${activeTab === "appearance" ? "active" : ""}`}
            onClick={() => setActiveTab("appearance")}
          >
            Външен вид
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "system"}
            className={`modal-tab ${activeTab === "system" ? "active" : ""}`}
            onClick={() => setActiveTab("system")}
          >
            Статус на системата
          </button>
        </div>

        <div className="modal-body">
          {activeTab === "retrieval" && (
            <div className="settings-stack">
              <div className="setting-card">
                <div className="setting-card-head">
                  <div>
                    <div className="setting-title">Брой цитирани разпоредби (Top-K)</div>
                    <div className="setting-desc">
                      Колко най-релевантни члена/алинеи да се подават към отговора.
                    </div>
                  </div>
                  <span className="setting-value-badge">{settings.topK}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={8}
                  value={settings.topK}
                  onChange={(e) => patch({ topK: Number(e.target.value) })}
                  className="styled-range"
                />
              </div>

              <div className="setting-card">
                <div className="setting-card-head">
                  <div>
                    <div className="setting-title">Cross-Encoder преподреждане</div>
                    <div className="setting-desc">
                      Втори етап с многоезичен модел ({status?.models.reranker ?? "mMARCO"}) за
                      максимална точност на Top-3.
                    </div>
                  </div>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={settings.useReranker}
                      onChange={(e) => patch({ useReranker: e.target.checked })}
                    />
                    <span className="switch-slider" />
                  </label>
                </div>
              </div>

              <div className="setting-card">
                <div className="setting-card-head">
                  <div>
                    <div className="setting-title">RRF константа (k)</div>
                    <div className="setting-desc">
                      Параметър на Reciprocal Rank Fusion за сливане на BM25 и FAISS (препоръчително: 60).
                    </div>
                  </div>
                  <input
                    type="number"
                    min={1}
                    max={200}
                    value={settings.rrfK}
                    onChange={(e) =>
                      patch({ rrfK: Math.max(1, Math.min(200, Number(e.target.value) || 60)) })
                    }
                    className="compact-number-input"
                  />
                </div>
              </div>

              <div className="setting-card">
                <div className="setting-card-head">
                  <div>
                    <div className="setting-title">Правилник по подразбиране</div>
                    <div className="setting-desc">
                      Ограничава търсенето до конкретен правилник или търси във всички 5 документа.
                    </div>
                  </div>
                  <select
                    className="compact-select"
                    value={settings.defaultDocument}
                    onChange={(e) => patch({ defaultDocument: e.target.value })}
                  >
                    <option value="">Всички правилници</option>
                    {status?.documents.map((doc) => (
                      <option key={doc.code} value={doc.code}>
                        {doc.code} ({doc.chunks})
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            </div>
          )}

          {activeTab === "appearance" && (
            <div className="settings-stack">
              <div className="setting-card">
                <div className="setting-title">Цветова тема</div>
                <div className="setting-desc">
                  Превключете между класическа светла и тъмна академична ФМИ тема.
                </div>
                <div className="segmented-control">
                  <button
                    type="button"
                    className={`seg-btn ${settings.theme === "light" ? "active" : ""}`}
                    onClick={() => patch({ theme: "light" })}
                  >
                    <SunIcon className="icon-sm" />
                    <span>Светла</span>
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${settings.theme === "dark" ? "active" : ""}`}
                    onClick={() => patch({ theme: "dark" })}
                  >
                    <MoonIcon className="icon-sm" />
                    <span>Тъмна</span>
                  </button>
                </div>
              </div>

              <div className="setting-card">
                <div className="setting-title">Размер на текста</div>
                <div className="segmented-control">
                  {(
                    [
                      ["compact", "Компактен"],
                      ["default", "Стандартен"],
                      ["large", "Голям"],
                    ] as const
                  ).map(([val, label]) => (
                    <button
                      key={val}
                      type="button"
                      className={`seg-btn ${settings.fontSize === val ? "active" : ""}`}
                      onClick={() => patch({ fontSize: val })}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="setting-card">
                <div className="setting-card-head">
                  <div>
                    <div className="setting-title">Автоматично показвай нормативния текст</div>
                    <div className="setting-desc">
                      Разгъва секцията с цитираните разпоредби автоматично под всеки отговор.
                    </div>
                  </div>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={settings.autoExpandSources}
                      onChange={(e) => patch({ autoExpandSources: e.target.checked })}
                    />
                    <span className="switch-slider" />
                  </label>
                </div>
              </div>

              <div className="setting-card">
                <div className="setting-card-head">
                  <div>
                    <div className="setting-title">IR Debug режим (за разработчици и защита)</div>
                    <div className="setting-desc">
                      Показва BM25/FAISS рангове, RRF/Rerank scores и латентност в милисекунди.
                    </div>
                  </div>
                  <label className="switch">
                    <input
                      type="checkbox"
                      checked={settings.debugMode}
                      onChange={(e) => patch({ debugMode: e.target.checked })}
                    />
                    <span className="switch-slider" />
                  </label>
                </div>
              </div>
            </div>
          )}

          {activeTab === "system" && (
            <div className="settings-stack">
              <div className="setting-card">
                <div className="setting-title">Индекси и нормативна база</div>
                <div className="diag-grid">
                  {status ? (
                    Object.entries(status.index_files).map(([name, ok]) => (
                      <div key={name} className="diag-item">
                        <span className="diag-key">{name}</span>
                        <span className={`diag-pill ${ok ? "ok" : "warn"}`}>
                          {ok ? "Зареден" : "Липсва"}
                        </span>
                      </div>
                    ))
                  ) : (
                    <div className="setting-desc">Няма връзка с backend API.</div>
                  )}
                </div>
              </div>

              {status && (
                <div className="setting-card">
                  <div className="setting-title">Активни AI модели</div>
                  <div className="diag-list">
                    <div className="diag-line">
                      <span>Embedding:</span>
                      <code>{status.models.embedding}</code>
                    </div>
                    <div className="diag-line">
                      <span>Cross-Encoder:</span>
                      <code>{status.models.reranker}</code>
                    </div>
                    <div className="diag-line">
                      <span>LLM модел:</span>
                      <code>
                        {status.models.llm}{" "}
                        ({status.llm_configured ? "API ключ активен" : "без API ключ"})
                      </code>
                    </div>
                    <div className="diag-line">
                      <span>Общо индексирани чънкове:</span>
                      <code>{status.total_chunks}</code>
                    </div>
                  </div>
                </div>
              )}

              <div className="setting-card danger-zone">
                <div className="setting-card-head">
                  <div>
                    <div className="setting-title">Изчистване на локалните данни</div>
                    <div className="setting-desc">
                      Изтрива запазената история на разговорите и отметките в този браузър.
                    </div>
                  </div>
                  <button
                    type="button"
                    className="btn-danger"
                    onClick={() => {
                      onClearAllData();
                      onClose();
                    }}
                  >
                    Изчисти всичко
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>

        <div className="modal-footer">
          <button
            type="button"
            className="btn-secondary"
            onClick={() => onUpdate(defaultSettings)}
          >
            Възстанови стандартни
          </button>
          <button type="button" className="btn-primary" onClick={onClose}>
            Готово
          </button>
        </div>
      </div>
    </div>
  );
}
