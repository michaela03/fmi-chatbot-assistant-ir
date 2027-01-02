export interface DocumentInfo {
  code: string;
  label: string;
  chunks: number;
}

export interface ApiStatus {
  indexes_ready: boolean;
  index_files: Record<string, boolean>;
  total_chunks: number;
  documents: DocumentInfo[];
  llm_configured: boolean;
  models: {
    embedding: string;
    reranker: string;
    llm: string;
  };
}

export interface ChunkItem {
  chunk_id: string;
  doc_name: string;
  chapter: string;
  section: string;
  article: string;
  paragraph: string;
  citation_label: string;
  content: string;
  rank: number | null;
  bm25_rank: number | null;
  bm25_score: number | null;
  dense_rank: number | null;
  dense_score: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
}

export interface Timings {
  retrieval_ms: number;
  rerank_ms: number;
  generation_ms: number;
}

export interface ChatResponse {
  answer: string;
  citations: string[];
  used_chunks: ChunkItem[];
  mode: "grounded_llm" | "retrieval_only";
  timings: Timings;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: string[];
  used_chunks?: ChunkItem[];
  mode?: "grounded_llm" | "retrieval_only";
  timings?: Timings;
  error?: boolean;
  timestamp: string;
}

export interface ChatThread {
  id: string;
  title: string;
  updatedAt: string;
  messages: ChatMessage[];
}

export interface StudentProfile {
  fullName: string;
  major: string;
  degree: "Бакалавър" | "Магистър" | "Докторант";
  year: number;
  studyForm: "Редовна" | "Задочна";
  facultyNumber: string;
}

export interface AppSettings {
  theme: "light" | "dark";
  fontSize: "compact" | "default" | "large";
  topK: number;
  rrfK: number;
  useReranker: boolean;
  debugMode: boolean;
  autoExpandSources: boolean;
  defaultDocument: string;
}

export interface SavedProvision {
  chunk_id: string;
  citation_label: string;
  doc_name: string;
  chapter: string;
  content: string;
  savedAt: string;
}
