import React from 'react';

interface AnimatedGaugeProps {
  probability: number; // 0 to 1
  ciLow: number;
  ciHigh: number;
  label?: string;
}

export const AnimatedGauge: React.FC<AnimatedGaugeProps> = ({
  probability,
  ciLow,
  ciHigh,
  label = '90-Day Resignation Probability',
}) => {
  const pct = Math.min(100, Math.max(0, probability * 100));
  const radius = 78;
  const circumference = 2 * Math.PI * radius;
  const strokeDashoffset = circumference - (pct / 100) * circumference;

  let bandText = 'Low Risk Outlook';
  let strokeColor = '#10B981';
  let textColorClass = 'text-emerald-600 dark:text-emerald-400';

  if (pct >= 45) {
    bandText = 'Elevated Risk Outlook';
    strokeColor = '#EF4444';
    textColorClass = 'text-red-600 dark:text-red-400';
  } else if (pct >= 25) {
    bandText = 'Moderate Risk Outlook';
    strokeColor = '#FF6B00';
    textColorClass = 'text-[#FF6B00] dark:text-[#FF8C42]';
  }

  return (
    <div className="flex flex-col items-center justify-center py-2">
      <div className="relative w-48 h-48 flex items-center justify-center">
        <svg className="w-48 h-48 -rotate-90" viewBox="0 0 180 180" aria-label={label}>
          <circle
            cx="90"
            cy="90"
            r={radius}
            fill="none"
            stroke="currentColor"
            strokeWidth="14"
            className="text-neutral-200 dark:text-neutral-800"
          />
          <circle
            cx="90"
            cy="90"
            r={radius}
            fill="none"
            stroke={strokeColor}
            strokeWidth="14"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={strokeDashoffset}
            style={{
              transition: 'stroke-dashoffset 650ms cubic-bezier(0.16, 1, 0.3, 1), stroke 250ms ease',
            }}
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center text-center px-4">
          <span className="font-mono text-4xl font-bold tracking-tight tabular-nums text-[#171717] dark:text-white">
            {pct.toFixed(1)}%
          </span>
          <span className={`mt-1 text-xs font-semibold ${textColorClass}`}>{bandText}</span>
        </div>
      </div>
      <div className="mt-2 text-center">
        <p className="text-xs font-medium text-neutral-600 dark:text-neutral-400">{label}</p>
        <p className="mt-0.5 font-mono text-xs tabular-nums text-neutral-500 dark:text-neutral-400">
          95% CI: {(ciLow * 100).toFixed(1)}% – {(ciHigh * 100).toFixed(1)}%
        </p>
      </div>
    </div>
  );
};
