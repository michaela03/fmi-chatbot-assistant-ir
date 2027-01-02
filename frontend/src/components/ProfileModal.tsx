import { useState } from "react";
import type { FormEvent } from "react";
import type { StudentProfile } from "../types";
import { CloseIcon } from "./Icons";

const FMI_MAJORS: string[] = [
  "Софтуерно инженерство",
  "Компютърни науки",
  "Информационни системи",
  "Информатика",
  "Приложна математика",
  "Математика",
  "Математика и информатика",
  "Статистика",
  "Анализ на данни",
];

interface ProfileModalProps {
  profile: StudentProfile;
  onSave: (updated: StudentProfile) => void;
  onClose: () => void;
}

export function getInitials(name: string): string {
  const parts = name
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (parts.length === 0) {
    return "СТ";
  }
  if (parts.length === 1) {
    return parts[0].slice(0, 2).toUpperCase();
  }
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
}

export function ProfileModal({ profile, onSave, onClose }: ProfileModalProps) {
  const [draft, setDraft] = useState<StudentProfile>(profile);

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault();
    onSave({
      ...draft,
      fullName: draft.fullName.trim() || "Студент на ФМИ",
      facultyNumber: draft.facultyNumber.trim(),
    });
    onClose();
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-card"
        role="dialog"
        aria-modal="true"
        aria-labelledby="profile-modal-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <div>
            <h2 id="profile-modal-title" className="modal-title">
              Профил на студента
            </h2>
            <p className="modal-subtitle">
              Персонализирайте академичния си профил във ФМИ — запазва се локално в браузъра.
            </p>
          </div>
          <button type="button" className="modal-close" onClick={onClose} aria-label="Затвори">
            <CloseIcon className="icon-md" />
          </button>
        </div>

        <form className="modal-body" onSubmit={handleSubmit}>
          <div className="profile-banner">
            <div className="profile-avatar-lg">{getInitials(draft.fullName)}</div>
            <div className="profile-banner-info">
              <div className="profile-banner-name">
                {draft.fullName.trim() || "Студент на ФМИ"}
              </div>
              <div className="profile-banner-meta">
                {draft.major} · {draft.degree} · {draft.year}. курс ({draft.studyForm})
              </div>
              {draft.facultyNumber && (
                <div className="profile-banner-fn">ФН: {draft.facultyNumber}</div>
              )}
            </div>
          </div>

          <div className="form-grid">
            <label className="form-field full">
              <span>Име и фамилия</span>
              <input
                type="text"
                value={draft.fullName}
                onChange={(e) => setDraft({ ...draft, fullName: e.target.value })}
                placeholder="Напр. Михаела Коларова"
              />
            </label>

            <label className="form-field full">
              <span>Специалност във ФМИ</span>
              <select
                value={draft.major}
                onChange={(e) => setDraft({ ...draft, major: e.target.value })}
              >
                {FMI_MAJORS.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </label>

            <label className="form-field">
              <span>Степен (ОКС)</span>
              <select
                value={draft.degree}
                onChange={(e) =>
                  setDraft({ ...draft, degree: e.target.value as StudentProfile["degree"] })
                }
              >
                <option value="Бакалавър">Бакалавър</option>
                <option value="Магистър">Магистър</option>
                <option value="Докторант">Докторант</option>
              </select>
            </label>

            <label className="form-field">
              <span>Курс</span>
              <select
                value={draft.year}
                onChange={(e) => setDraft({ ...draft, year: Number(e.target.value) })}
              >
                {[1, 2, 3, 4].map((yr) => (
                  <option key={yr} value={yr}>
                    {yr}. курс
                  </option>
                ))}
              </select>
            </label>

            <label className="form-field">
              <span>Форма на обучение</span>
              <select
                value={draft.studyForm}
                onChange={(e) =>
                  setDraft({
                    ...draft,
                    studyForm: e.target.value as StudentProfile["studyForm"],
                  })
                }
              >
                <option value="Редовна">Редовна</option>
                <option value="Задочна">Задочна</option>
              </select>
            </label>

            <label className="form-field">
              <span>Факултетен номер (по желание)</span>
              <input
                type="text"
                value={draft.facultyNumber}
                onChange={(e) => setDraft({ ...draft, facultyNumber: e.target.value })}
                placeholder="Напр. 0MI0600123"
              />
            </label>
          </div>

          <div className="modal-footer">
            <button type="button" className="btn-secondary" onClick={onClose}>
              Отказ
            </button>
            <button type="submit" className="btn-primary">
              Запази профила
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
