import type { SVGProps } from "react";

interface FmiLogoProps extends SVGProps<SVGSVGElement> {
  size?: number;
}

export function FmiLogo({ size = 44, ...props }: FmiLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-label="ФМИ Софийски университет"
      {...props}
    >
      <defs>
        <linearGradient id="fmiShieldBg" x1="8" y1="6" x2="56" y2="58" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#1e56a0" />
          <stop offset="100%" stopColor="#0d2647" />
        </linearGradient>
        <linearGradient id="fmiGoldRim" x1="10" y1="6" x2="54" y2="58" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#e5c16b" />
          <stop offset="55%" stopColor="#c69738" />
          <stop offset="100%" stopColor="#9c7322" />
        </linearGradient>
      </defs>

      <path
        d="M32 4L54 12V30.5C54 44.6 44.6 55.2 32 60C19.4 55.2 10 44.6 10 30.5V12L32 4Z"
        fill="url(#fmiShieldBg)"
        stroke="url(#fmiGoldRim)"
        strokeWidth="2.4"
      />

      <path
        d="M32 8.5L49.5 14.9V30.2C49.5 41.8 41.8 50.6 32 54.8C22.2 50.6 14.5 41.8 14.5 30.2V14.9L32 8.5Z"
        stroke="rgba(229, 193, 107, 0.35)"
        strokeWidth="1"
      />

      {/* Geometric graph + compass motif (Mathematics & Informatics) */}
      <circle cx="32" cy="21" r="2.2" fill="#e5c16b" />
      <circle cx="22.5" cy="27.5" r="1.9" fill="#9bc2f2" />
      <circle cx="41.5" cy="27.5" r="1.9" fill="#9bc2f2" />
      <path
        d="M22.5 27.5L32 21L41.5 27.5"
        stroke="rgba(229, 193, 107, 0.75)"
        strokeWidth="1.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M20 33.5H44"
        stroke="rgba(229, 193, 107, 0.45)"
        strokeWidth="1"
        strokeLinecap="round"
      />

      <text
        x="32"
        y="44.5"
        textAnchor="middle"
        fill="#FFFFFF"
        fontFamily="Inter, -apple-system, BlinkMacSystemFont, sans-serif"
        fontWeight="700"
        fontSize="12.5"
        letterSpacing="0.8"
      >
        ФМИ
      </text>
    </svg>
  );
}
