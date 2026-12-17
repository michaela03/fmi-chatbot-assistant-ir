import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent, KeyboardEvent } from "react";
import { BookmarksModal } from "./components/BookmarksModal";
import { FmiLogo } from "./components/FmiLogo";
import {
  BookmarkIcon,
  ChatIcon,
  CheckIcon,
  CloseIcon,
  CopyIcon,
  MenuIcon,
  MoonIcon,
  PanelLeftIcon,
  PlusIcon,
  SendIcon,
  SettingsIcon,
  SunIcon,
  TrashIcon,
} from "./components/Icons";
import { ProfileModal, getInitials } from "./components/ProfileModal";
import { SettingsModal } from "./components/SettingsModal";
import { SourceList } from "./components/SourceList";
import type {
  ApiStatus,
  AppSettings,
  ChatMessage,
  ChatResponse,
  ChatThread,
  ChunkItem,
  SavedProvision,
  StudentProfile,
} from "./types";

interface QuickPrompt {
  topic: string;
  question: string;
  docFilter?: string;
}

const STORAGE_KEYS = {
  profile: "fmi_assistant_profile_v1",
  settings: "fmi_assistant_settings_v1",
  threads: "fmi_assistant_threads_v1",
  bookmarks: "fmi_assistant_bookmarks_v1",
};

const DEFAULT_PROFILE: StudentProfile = {
  fullName: "Студент на ФМИ",
  major: "Софтуерно инженерство",
  degree: "Бакалавър",
  year: 3,
  studyForm: "Редовна",
  facultyNumber: "",
};

const DEFAULT_SETTINGS: AppSettings = {
  theme: "light",
  fontSize: "default",
  topK: 3,
  rrfK: 60,
  useReranker: true,
  debugMode: false,
  autoExpandSources: false,
  defaultDocument: "",
};

const QUICK_PROMPTS: QuickPrompt[] = [
  {
    topic: "Заверки и сесии",
    question: "Какво следва при незаверен семестър по дисциплина?",
  },
  {
    topic: "Записване на курс",
    question: "Колко изпита мога да влача за записване в по-горен курс?",
  },
  {
    topic: "Стипендии",
    question: "Какви са условията за кандидатстване за стипендия за успех?",
    docFilter: "STIPENDII",
  },
  {
    topic: "Общежития",
    question: "Кои студенти се настаняват с предимство в студентско общежитие?",
    docFilter: "OBSHTEZHITIYA",
  },
  {
    topic: "ECTS кредити",
    question: "Как се прилага Европейската система за трансфер и натрупване на кредити?",
    docFilter: "ECTS_KREDITI",
  },
  {
    topic: "Проверка за халюцинации",
    question: "Колко струва кафето в студентския стол?",
  },
];

const CITATION_SPLIT_RE =
  /(\[[^\]]*(?:Чл\.\s*\d+|§\s*\d+|ал\.\s*\d+|PODSU|PUDSU|STIPENDII|OBSHTEZHITIYA|ECTS_KREDITI)[^\]]*\])/g;

function loadStored<T>(key: string, fallback: T): T {
  try {
    const raw = window.localStorage.getItem(key);
    if (!raw) {
      return fallback;
    }
    const parsed = JSON.parse(raw) as T;
    if (typeof fallback === "object" && fallback !== null && !Array.isArray(fallback)) {
      return { ...fallback, ...(parsed as Record<string, unknown>) };
    }
    return parsed;
  } catch {
    return fallback;
  }
}

function formatTime(): string {
  return new Date().toLocaleTimeString("bg-BG", {
    hour: "2-digit",
    minute: "2-digit",
  });
}

function truncateTitle(text: string): string {
  const clean = text.trim();
  return clean.length > 44 ? `${clean.slice(0, 41)}...` : clean;
}

function renderAnswerWithCitations(
  text: string,
  onCitationClick: (citation: string) => void
) {
  const paragraphs = text.split(/\n{2,}/);
  return paragraphs.map((paragraph, pIdx) => {
    const parts = paragraph.split(CITATION_SPLIT_RE);
    return (
      <p key={pIdx} className="answer-paragraph">
        {parts.map((part, idx) => {
          if (part.startsWith("[") && part.endsWith("]") && CITATION_SPLIT_RE.test(part)) {
            CITATION_SPLIT_RE.lastIndex = 0;
            return (
              <button
                key={idx}
                type="button"
                className="citation-chip"
                onClick={() => onCitationClick(part)}
              >
                {part}
              </button>
            );
          }
          CITATION_SPLIT_RE.lastIndex = 0;
          return <Fragment key={idx}>{part}</Fragment>;
        })}
      </p>
    );
  });
}

export default function App() {
  const [status, setStatus] = useState<ApiStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);

  const [profile, setProfile] = useState<StudentProfile>(() =>
    loadStored(STORAGE_KEYS.profile, DEFAULT_PROFILE)
  );
  const [settings, setSettings] = useState<AppSettings>(() =>
    loadStored(STORAGE_KEYS.settings, DEFAULT_SETTINGS)
  );
  const [threads, setThreads] = useState<ChatThread[]>(() =>
    loadStored(STORAGE_KEYS.threads, [])
  );
  const [bookmarks, setBookmarks] = useState<SavedProvision[]>(() =>
    loadStored(STORAGE_KEYS.bookmarks, [])
  );

  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [documentFilter, setDocumentFilter] = useState<string>(settings.defaultDocument);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [bookmarksOpen, setBookmarksOpen] = useState(false);

  const [expandedSources, setExpandedSources] = useState<Record<string, boolean>>({});
  const [highlightedCitation, setHighlightedCitation] = useState<Record<string, string | null>>(
    {}
  );
  const [copiedMessageId, setCopiedMessageId] = useState<string | null>(null);

  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const activeThread = useMemo(
    () => threads.find((t) => t.id === activeThreadId) ?? null,
    [threads, activeThreadId]
  );
  const messages = activeThread?.messages ?? [];

  const bookmarkedIds = useMemo(
    () => new Set(bookmarks.map((b) => b.chunk_id)),
    [bookmarks]
  );

  useEffect(() => {
    window.localStorage.setItem(STORAGE_KEYS.profile, JSON.stringify(profile));
  }, [profile]);

  useEffect(() => {
    window.localStorage.setItem(STORAGE_KEYS.settings, JSON.stringify(settings));
    document.documentElement.dataset.theme = settings.theme;
    document.documentElement.dataset.fontSize = settings.fontSize;
  }, [settings]);

  useEffect(() => {
    window.localStorage.setItem(STORAGE_KEYS.threads, JSON.stringify(threads));
  }, [threads]);

  useEffect(() => {
    window.localStorage.setItem(STORAGE_KEYS.bookmarks, JSON.stringify(bookmarks));
  }, [bookmarks]);

  useEffect(() => {
    fetch("/api/status")
      .then((res) => {
        if (!res.ok) {
          throw new Error(`API status ${res.status}`);
        }
        return res.json() as Promise<ApiStatus>;
      })
      .then((data) => {
        setStatus(data);
        setStatusError(null);
      })
      .catch(() => {
        setStatusError(
          "Backend API не отговаря. Стартирайте: uvicorn src.api:app --reload --port 8000"
        );
      });
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, isLoading]);

  const handleSettingsUpdate = (next: AppSettings) => {
    if (next.defaultDocument !== settings.defaultDocument) {
      setDocumentFilter(next.defaultDocument);
    }
    setSettings(next);
  };

  const toggleBookmark = (chunk: ChunkItem) => {
    setBookmarks((prev) => {
      const exists = prev.some((item) => item.chunk_id === chunk.chunk_id);
      if (exists) {
        return prev.filter((item) => item.chunk_id !== chunk.chunk_id);
      }
      const next: SavedProvision = {
        chunk_id: chunk.chunk_id,
        citation_label: chunk.citation_label || chunk.chunk_id,
        doc_name: chunk.doc_name,
        chapter: chunk.chapter,
        content: chunk.content,
        savedAt: new Date().toISOString(),
      };
      return [next, ...prev];
    });
  };

  const sendMessage = async (rawQuestion: string, overrideDocFilter?: string) => {
    const trimmed = rawQuestion.trim();
    if (!trimmed || isLoading) {
      return;
    }

    const activeFilter = overrideDocFilter !== undefined ? overrideDocFilter : documentFilter;
    if (overrideDocFilter !== undefined) {
      setDocumentFilter(overrideDocFilter);
    }

    const nowTime = formatTime();
    const userMsg: ChatMessage = {
      id: `user-${Date.now()}`,
      role: "user",
      content: trimmed,
      timestamp: nowTime,
    };

    let targetThreadId = activeThreadId;
    if (!targetThreadId) {
      targetThreadId = `thread-${Date.now()}`;
      const newThread: ChatThread = {
        id: targetThreadId,
        title: truncateTitle(trimmed),
        updatedAt: nowTime,
        messages: [userMsg],
      };
      setThreads((prev) => [newThread, ...prev].slice(0, 20));
      setActiveThreadId(targetThreadId);
    } else {
      setThreads((prev) =>
        prev.map((t) =>
          t.id === targetThreadId
            ? { ...t, updatedAt: nowTime, messages: [...t.messages, userMsg] }
            : t
        )
      );
    }

    setInput("");
    setIsLoading(true);
    setMobileMenuOpen(false);

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: trimmed,
          top_k: settings.topK,
          rrf_k: settings.rrfK,
          use_reranker: settings.useReranker,
          document_filter: activeFilter || null,
        }),
      });

      if (!response.ok) {
        const errBody = await response.json().catch(() => ({}));
        throw new Error(errBody.detail || `HTTP грешка ${response.status}`);
      }

      const data = (await response.json()) as ChatResponse;
      const assistantId = `assistant-${Date.now()}`;
      const assistantMsg: ChatMessage = {
        id: assistantId,
        role: "assistant",
        content: data.answer,
        citations: data.citations,
        used_chunks: data.used_chunks,
        mode: data.mode,
        timings: data.timings,
        timestamp: formatTime(),
      };

      setThreads((prev) =>
        prev.map((t) =>
          t.id === targetThreadId
            ? { ...t, updatedAt: assistantMsg.timestamp, messages: [...t.messages, assistantMsg] }
            : t
        )
      );

      if (settings.autoExpandSources || data.mode === "retrieval_only") {
        setExpandedSources((prev) => ({ ...prev, [assistantId]: true }));
      }
    } catch (err) {
      const detail = err instanceof Error ? err.message : "Неочаквана грешка при заявката.";
      const errMsg: ChatMessage = {
        id: `err-${Date.now()}`,
        role: "assistant",
        content: detail,
        error: true,
        timestamp: formatTime(),
      };
      setThreads((prev) =>
        prev.map((t) =>
          t.id === targetThreadId
            ? { ...t, updatedAt: errMsg.timestamp, messages: [...t.messages, errMsg] }
            : t
        )
      );
    } finally {
      setIsLoading(false);
    }
  };

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    void sendMessage(input);
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void sendMessage(input);
    }
  };

  const handleCitationClick = (msgId: string, citation: string) => {
    setExpandedSources((prev) => ({ ...prev, [msgId]: true }));
    setHighlightedCitation((prev) => ({ ...prev, [msgId]: citation }));
  };

  const handleCopyAnswer = async (msg: ChatMessage) => {
    try {
      await navigator.clipboard.writeText(msg.content);
      setCopiedMessageId(msg.id);
      window.setTimeout(() => setCopiedMessageId(null), 1600);
    } catch {
      setCopiedMessageId(null);
    }
  };

  const startNewChat = () => {
    setActiveThreadId(null);
    setMobileMenuOpen(false);
    textareaRef.current?.focus();
  };

  const deleteThread = (threadId: string) => {
    setThreads((prev) => prev.filter((t) => t.id !== threadId));
    if (activeThreadId === threadId) {
      setActiveThreadId(null);
    }
  };

  const clearAllLocalData = () => {
    setThreads([]);
    setBookmarks([]);
    setActiveThreadId(null);
    setExpandedSources({});
    setHighlightedCitation({});
  };

  const firstName =
    profile.fullName.trim() && profile.fullName.trim() !== DEFAULT_PROFILE.fullName
      ? profile.fullName.trim().split(/\s+/)[0]
      : null;

  return (
    <div className="app-shell">
      {mobileMenuOpen && (
        <div className="sidebar-backdrop" onClick={() => setMobileMenuOpen(false)} />
      )}

      <aside className={`sidebar ${mobileMenuOpen ? "open" : ""} ${sidebarCollapsed ? "collapsed" : ""}`}>
        <div className="sidebar-inner">
          <div className="brand-header">
            <FmiLogo size={44} className="brand-logo-svg" />
            <div className="brand-meta">
              <div className="brand-title">ФМИ Асистент</div>
              <div className="brand-subtitle">СУ „Св. Климент Охридски“</div>
            </div>
            <button
              type="button"
              className="sidebar-collapse-btn"
              onClick={() => setSidebarCollapsed(true)}
              title="Скрий страничното меню"
              aria-label="Скрий страничното меню"
            >
              <PanelLeftIcon className="icon-sm" />
            </button>
            <button
              type="button"
              className="mobile-close-btn"
              onClick={() => setMobileMenuOpen(false)}
              aria-label="Затвори менюто"
            >
              <CloseIcon className="icon-md" />
            </button>
          </div>

        <button type="button" className="new-chat-btn" onClick={startNewChat}>
          <PlusIcon className="icon-sm" />
          <span>Нов разговор</span>
        </button>

        <div className="sidebar-scroll">
          {threads.length > 0 && (
            <div className="sidebar-section">
              <div className="sidebar-label">Последни разговори</div>
              <div className="thread-list">
                {threads.map((thread) => (
                  <div
                    key={thread.id}
                    className={`thread-item ${thread.id === activeThreadId ? "active" : ""}`}
                  >
                    <button
                      type="button"
                      className="thread-select-btn"
                      onClick={() => {
                        setActiveThreadId(thread.id);
                        setMobileMenuOpen(false);
                      }}
                    >
                      <ChatIcon className="icon-xs" />
                      <span className="thread-title">{thread.title}</span>
                    </button>
                    <button
                      type="button"
                      className="thread-delete-btn"
                      onClick={() => deleteThread(thread.id)}
                      aria-label="Изтрий разговор"
                    >
                      <TrashIcon className="icon-xs" />
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="sidebar-section">
            <div className="sidebar-label">Филтър по правилник</div>
            <div className="doc-filter-list">
              <button
                type="button"
                className={`doc-filter-btn ${documentFilter === "" ? "active" : ""}`}
                onClick={() => setDocumentFilter("")}
              >
                <span>Всички правилници</span>
                {status && <span className="doc-count">{status.total_chunks}</span>}
              </button>
              {status?.documents.map((doc) => (
                <button
                  key={doc.code}
                  type="button"
                  className={`doc-filter-btn ${documentFilter === doc.code ? "active" : ""}`}
                  onClick={() => setDocumentFilter(doc.code)}
                  title={doc.label}
                >
                  <span className="doc-name-text">{doc.code}</span>
                  <span className="doc-count">{doc.chunks}</span>
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="sidebar-bottom">
          <div className="sidebar-quick-actions">
            <button
              type="button"
              className="sidebar-action-btn"
              onClick={() => setBookmarksOpen(true)}
            >
              <span className="sidebar-action-left">
                <BookmarkIcon className="icon-sm" />
                <span>Запазени разпоредби</span>
              </span>
              {bookmarks.length > 0 && <span className="doc-count">{bookmarks.length}</span>}
            </button>

            <button
              type="button"
              className="sidebar-action-btn"
              onClick={() => setSettingsOpen(true)}
            >
              <span className="sidebar-action-left">
                <SettingsIcon className="icon-sm" />
                <span>Настройки</span>
              </span>
              <span className="status-inline">
                <span className={`status-dot ${status?.indexes_ready ? "ok" : "warn"}`} />
              </span>
            </button>
          </div>

          <button
            type="button"
            className="profile-card-btn"
            onClick={() => setProfileOpen(true)}
            title="Редактирай студентския профил"
          >
            <div className="profile-avatar">{getInitials(profile.fullName)}</div>
            <div className="profile-info">
              <div className="profile-name">{profile.fullName}</div>
              <div className="profile-sub">
                {profile.major} · {profile.year}. курс
              </div>
            </div>
          </button>
        </div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="topbar-left">
            {sidebarCollapsed && (
              <button
                type="button"
                className="desktop-expand-btn"
                onClick={() => setSidebarCollapsed(false)}
                title="Покажи страничното меню"
                aria-label="Покажи страничното меню"
              >
                <PanelLeftIcon className="icon-sm" />
              </button>
            )}
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Отвори менюто"
            >
              <MenuIcon className="icon-md" />
            </button>
            <div className="topbar-title-group">
              <h1 className="topbar-title">
                <span className="title-desktop">Студентски административен асистент</span>
                <span className="title-mobile">ФМИ Асистент</span>
              </h1>
              <div className="topbar-sub">
                ФМИ · СУ · Hybrid RAG (BM25 + FAISS + RRF + Cross-Encoder)
              </div>
            </div>
          </div>

          <div className="topbar-actions">
            {documentFilter && (
              <button
                type="button"
                className="active-filter-pill"
                onClick={() => setDocumentFilter("")}
              >
                <span>Филтър: {documentFilter}</span>
                <CloseIcon className="icon-xs" />
              </button>
            )}

            <button
              type="button"
              className={`debug-chip ${settings.debugMode ? "active" : ""}`}
              onClick={() => handleSettingsUpdate({ ...settings, debugMode: !settings.debugMode })}
            >
              IR Debug: {settings.debugMode ? "ON" : "OFF"}
            </button>

            <button
              type="button"
              className="icon-action-btn"
              onClick={() =>
                handleSettingsUpdate({
                  ...settings,
                  theme: settings.theme === "light" ? "dark" : "light",
                })
              }
              title={settings.theme === "light" ? "Превключи на тъмна тема" : "Превключи на светла тема"}
              aria-label="Смяна на тема"
            >
              {settings.theme === "light" ? (
                <MoonIcon className="icon-sm" />
              ) : (
                <SunIcon className="icon-sm" />
              )}
            </button>

            <button
              type="button"
              className="icon-action-btn"
              onClick={() => setSettingsOpen(true)}
              title="Настройки"
              aria-label="Настройки"
            >
              <SettingsIcon className="icon-sm" />
            </button>

            <button
              type="button"
              className="topbar-profile-btn"
              onClick={() => setProfileOpen(true)}
              title="Студентски профил"
            >
              <span className="topbar-avatar">{getInitials(profile.fullName)}</span>
              <span className="topbar-profile-name">{profile.fullName}</span>
            </button>
          </div>
        </header>

        {statusError && <div className="alert-banner">{statusError}</div>}

        <section className="chat-viewport">
          {messages.length === 0 ? (
            <div className="welcome-wrap">
              <div className="welcome-logo-ring">
                <FmiLogo size={52} />
              </div>

              <div className="welcome-student-pill">
                <span>
                  {profile.major} · {profile.degree} · {profile.year}. курс ({profile.studyForm})
                </span>
              </div>

              <h2 className="welcome-heading">
                {firstName
                  ? `Здравей, ${firstName} — с какво мога да ти помогна?`
                  : "С какво мога да ти помогна днес?"}
              </h2>
              <p className="welcome-copy">
                Задай въпрос на разговорен български за изпити, заверки, стипендии, общежития или
                ECTS кредити. Всеки отговор е подкрепен с точен член и алинея от правилниците на СУ.
              </p>

              <div className="prompt-grid">
                {QUICK_PROMPTS.map((item) => (
                  <button
                    key={item.question}
                    type="button"
                    className="prompt-card"
                    onClick={() => void sendMessage(item.question, item.docFilter ?? "")}
                  >
                    <span className="prompt-topic">{item.topic}</span>
                    <span className="prompt-question">{item.question}</span>
                  </button>
                ))}
              </div>

              {status && (
                <div className="welcome-stats-bar">
                  <span>{status.documents.length} официални правилника</span>
                  <span className="dot-sep" />
                  <span>{status.total_chunks} индексирани разпоредби</span>
                  <span className="dot-sep" />
                  <span>
                    {status.llm_configured
                      ? `Активен LLM (${status.models.llm})`
                      : "Режим на търсене (без LLM ключ)"}
                  </span>
                </div>
              )}
            </div>
          ) : (
            <div className="messages-container">
              {messages.map((msg) => (
                <div key={msg.id} className={`message-row ${msg.role}`}>
                  {msg.role === "assistant" && (
                    <div className="avatar-crest" aria-hidden="true">
                      <FmiLogo size={34} />
                    </div>
                  )}

                  <div className={`message-bubble ${msg.role} ${msg.error ? "error" : ""}`}>
                    <div className="message-meta">
                      <div className="message-meta-left">
                        <span className="message-author">
                          {msg.role === "user" ? profile.fullName : "ФМИ Асистент"}
                        </span>
                        <span className="message-time">{msg.timestamp}</span>
                        {msg.mode === "retrieval_only" && (
                          <span className="mode-badge">Само търсене</span>
                        )}
                      </div>
                      {msg.role === "assistant" && !msg.error && (
                        <button
                          type="button"
                          className="msg-copy-btn"
                          onClick={() => void handleCopyAnswer(msg)}
                          title="Копирай отговора"
                        >
                          {copiedMessageId === msg.id ? (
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
                      )}
                    </div>

                    <div className="message-body">
                      {msg.role === "assistant"
                        ? renderAnswerWithCitations(msg.content, (citation) =>
                            handleCitationClick(msg.id, citation)
                          )
                        : msg.content}
                    </div>

                    {msg.citations && msg.citations.length > 0 && (
                      <div className="citation-summary">
                        {msg.citations.map((cit) => (
                          <button
                            key={cit}
                            type="button"
                            className="citation-pill"
                            onClick={() => handleCitationClick(msg.id, cit)}
                          >
                            {cit}
                          </button>
                        ))}
                      </div>
                    )}

                    {msg.used_chunks && msg.used_chunks.length > 0 && (
                      <SourceList
                        chunks={msg.used_chunks}
                        timings={msg.timings}
                        debugMode={settings.debugMode}
                        expanded={Boolean(expandedSources[msg.id])}
                        highlightedCitation={highlightedCitation[msg.id] ?? null}
                        bookmarkedIds={bookmarkedIds}
                        onToggleBookmark={toggleBookmark}
                        onToggle={() =>
                          setExpandedSources((prev) => ({
                            ...prev,
                            [msg.id]: !prev[msg.id],
                          }))
                        }
                      />
                    )}
                  </div>
                </div>
              ))}

              {isLoading && (
                <div className="message-row assistant">
                  <div className="avatar-crest" aria-hidden="true">
                    <FmiLogo size={34} />
                  </div>
                  <div className="message-bubble assistant loading-bubble">
                    <div className="typing-dots" aria-label="Търсене в правилниците">
                      <span />
                      <span />
                      <span />
                    </div>
                    <span className="loading-text">
                      Търся в правилниците (BM25 + FAISS + Cross-Encoder)...
                    </span>
                  </div>
                </div>
              )}

              <div ref={chatEndRef} />
            </div>
          )}
        </section>

        <footer className="composer-wrap">
          <form className="composer-form" onSubmit={handleSubmit}>
            <textarea
              ref={textareaRef}
              className="composer-input"
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Задай въпрос за правилниците на СУ / ФМИ..."
              disabled={isLoading}
            />
            <button
              type="submit"
              className="send-btn"
              disabled={isLoading || !input.trim()}
              aria-label="Изпрати въпрос"
            >
              <SendIcon className="icon-sm" />
              <span className="send-label">Изпрати</span>
            </button>
          </form>
          <p className="composer-disclaimer">
            Отговорите се базират единствено на официалните правилници на СУ и ФМИ. При важни
            административни срокове проверявайте и в СУСИ / отдел „Студенти“.
          </p>
        </footer>
      </main>

      {profileOpen && (
        <ProfileModal
          profile={profile}
          onSave={setProfile}
          onClose={() => setProfileOpen(false)}
        />
      )}

      {settingsOpen && (
        <SettingsModal
          settings={settings}
          defaultSettings={DEFAULT_SETTINGS}
          status={status}
          onUpdate={handleSettingsUpdate}
          onClearAllData={clearAllLocalData}
          onClose={() => setSettingsOpen(false)}
        />
      )}

      {bookmarksOpen && (
        <BookmarksModal
          bookmarks={bookmarks}
          onRemove={(chunkId) =>
            setBookmarks((prev) => prev.filter((item) => item.chunk_id !== chunkId))
          }
          onClose={() => setBookmarksOpen(false)}
        />
      )}
    </div>
  );
}
