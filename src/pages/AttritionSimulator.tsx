import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  BrainCircuit,
  CalendarClock,
  CheckCircle2,
  Play,
  ShieldCheck,
  Sparkles,
  UserCog,
} from 'lucide-react';
import { AnimatedGauge } from '../components/AnimatedGauge';
import { CHART_COLORS, PlotlyChart } from '../components/PlotlyChart';
import { AttritionModelBundle, predictSingleProfile } from '../ml/attritionEngine';
import {
  AIPredictionExplanation,
  SimulatorProfileInput,
  SingleProfilePredictionResult,
  WorkforceDataset,
} from '../types/workforce';
import { getUniqueOptions } from '../utils/formatters';

interface AttritionSimulatorProps {
  dataset: WorkforceDataset;
  modelBundle: AttritionModelBundle;
  isDark: boolean;
}

const SAMPLE_PROFILES: Array<{
  id: string;
  title: string;
  subtitle: string;
  profile: SimulatorProfileInput;
}> = [
  {
    id: 'high-risk',
    title: 'High-Risk Field Technician',
    subtitle: 'Fort McMurray · Night Shift · High Overtime',
    profile: {
      Department: 'Maintenance',
      Job_Role: 'Maintenance Technician',
      Work_Location: 'Fort McMurray',
      Shift_Pattern: 'Night',
      Work_Arrangement: 'Field',
      Employment_Type: 'Permanent',
      Annual_Salary_CAD: 92000,
      Tenure_Months: 24,
      Overtime_Hours_Last_30_Days: 28,
      Workload_Score: 5,
      Job_Satisfaction_Score: 1,
      Work_Life_Balance_Score: 1,
      Manager_Support_Score: 2,
      Engagement_Score: 36,
      Performance_Rating: 3,
      Training_Hours_Last_90_Days: 4,
      Months_Since_Last_Promotion: 36,
      Absence_Days_Last_90_Days: 4,
    },
  },
  {
    id: 'moderate-risk',
    title: 'Moderate-Risk Corporate Analyst',
    subtitle: 'Calgary · Day Shift · Stalled Progression',
    profile: {
      Department: 'Logistics',
      Job_Role: 'Supply Chain Analyst',
      Work_Location: 'Calgary',
      Shift_Pattern: 'Day',
      Work_Arrangement: 'Office',
      Employment_Type: 'Permanent',
      Annual_Salary_CAD: 112000,
      Tenure_Months: 62,
      Overtime_Hours_Last_30_Days: 17,
      Workload_Score: 4,
      Job_Satisfaction_Score: 3,
      Work_Life_Balance_Score: 3,
      Manager_Support_Score: 3,
      Engagement_Score: 64,
      Performance_Rating: 4,
      Training_Hours_Last_90_Days: 20,
      Months_Since_Last_Promotion: 48,
      Absence_Days_Last_90_Days: 2,
    },
  },
  {
    id: 'low-risk',
    title: 'Low-Risk Senior Engineer',
    subtitle: 'Calgary · Day Shift · High Satisfaction',
    profile: {
      Department: 'Engineering',
      Job_Role: 'Project Engineer',
      Work_Location: 'Calgary',
      Shift_Pattern: 'Day',
      Work_Arrangement: 'Office',
      Employment_Type: 'Permanent',
      Annual_Salary_CAD: 146000,
      Tenure_Months: 118,
      Overtime_Hours_Last_30_Days: 6,
      Workload_Score: 2,
      Job_Satisfaction_Score: 5,
      Work_Life_Balance_Score: 4,
      Manager_Support_Score: 5,
      Engagement_Score: 92,
      Performance_Rating: 5,
      Training_Hours_Last_90_Days: 42,
      Months_Since_Last_Promotion: 14,
      Absence_Days_Last_90_Days: 1,
    },
  },
];

export const AttritionSimulator: React.FC<AttritionSimulatorProps> = ({
  dataset,
  modelBundle,
  isDark,
}) => {
  const [activePresetId, setActivePresetId] = useState<string>('high-risk');
  const [form, setForm] = useState<SimulatorProfileInput>(SAMPLE_PROFILES[0].profile);
  const [predictedProfile, setPredictedProfile] = useState<SimulatorProfileInput>(
    SAMPLE_PROFILES[0].profile,
  );
  const [prediction, setPrediction] = useState<SingleProfilePredictionResult>(() =>
    predictSingleProfile(SAMPLE_PROFILES[0].profile, modelBundle),
  );
  const [validationError, setValidationError] = useState<string | null>(null);
  const [aiExplanation, setAiExplanation] = useState<AIPredictionExplanation | null>(null);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);

  const departments = useMemo(() => getUniqueOptions(dataset.all, 'Department'), [dataset.all]);
  const locations = useMemo(() => getUniqueOptions(dataset.all, 'Work_Location'), [dataset.all]);
  const shifts = useMemo(() => getUniqueOptions(dataset.all, 'Shift_Pattern'), [dataset.all]);
  const arrangements = useMemo(
    () => getUniqueOptions(dataset.all, 'Work_Arrangement'),
    [dataset.all],
  );
  const employmentTypes = useMemo(
    () => getUniqueOptions(dataset.all, 'Employment_Type'),
    [dataset.all],
  );

  const rolesForDepartment = useMemo(() => {
    const deptRecords = dataset.all.filter((r) => r.Department === form.Department);
    const roles = getUniqueOptions(deptRecords.length > 0 ? deptRecords : dataset.all, 'Job_Role');
    return roles;
  }, [dataset.all, form.Department]);

  const isDirty = JSON.stringify(form) !== JSON.stringify(predictedProfile);

  // Recompute prediction when modelBundle changes (e.g. new CSV uploaded)
  useEffect(() => {
    setPrediction(predictSingleProfile(predictedProfile, modelBundle));
    setAiExplanation(null);
  }, [modelBundle, predictedProfile]);

  const handleDepartmentChange = (dept: string) => {
    const deptRoles = getUniqueOptions(
      dataset.all.filter((r) => r.Department === dept),
      'Job_Role',
    );
    const nextRole = deptRoles.includes(form.Job_Role) ? form.Job_Role : deptRoles[0] ?? form.Job_Role;
    const isFieldDept = ['Drilling', 'Production', 'Maintenance', 'HSE'].includes(dept);
    setActivePresetId('custom');
    setForm((f) => ({
      ...f,
      Department: dept,
      Job_Role: nextRole,
      Work_Arrangement: isFieldDept && arrangements.includes('Field') ? 'Field' : f.Work_Arrangement,
    }));
  };

  const loadPreset = (presetId: string) => {
    const found = SAMPLE_PROFILES.find((p) => p.id === presetId);
    if (!found) return;
    setActivePresetId(found.id);
    setForm(found.profile);
    setPredictedProfile(found.profile);
    setPrediction(predictSingleProfile(found.profile, modelBundle));
    setValidationError(null);
    setAiExplanation(null);
    setAiError(null);
  };

  const validateAndPredict = (e: React.FormEvent) => {
    e.preventDefault();
    if (form.Annual_Salary_CAD < 30000 || form.Annual_Salary_CAD > 400000) {
      setValidationError('Annual Salary (CAD) must be between $30,000 and $400,000.');
      return;
    }
    if (form.Tenure_Months < 0 || form.Tenure_Months > 600) {
      setValidationError('Employee Tenure must be between 0 and 600 months.');
      return;
    }
    if (form.Overtime_Hours_Last_30_Days < 0 || form.Overtime_Hours_Last_30_Days > 160) {
      setValidationError('Monthly Overtime must be between 0 and 160 hours.');
      return;
    }
    if (form.Engagement_Score < 0 || form.Engagement_Score > 100) {
      setValidationError('Engagement Score must be between 0 and 100.');
      return;
    }
    setValidationError(null);
    setPredictedProfile(form);
    const result = predictSingleProfile(form, modelBundle);
    setPrediction(result);
    setAiExplanation(null);
    setAiError(null);
  };

  const requestAIExplanation = async () => {
    setAiLoading(true);
    setAiError(null);
    try {
      const res = await fetch('/api/ai/explain-prediction', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          profile: predictedProfile,
          predictions: {
            prob30Pct: prediction.prob30 !== null ? Number((prediction.prob30 * 100).toFixed(1)) : null,
            prob60Pct: prediction.prob60 !== null ? Number((prediction.prob60 * 100).toFixed(1)) : null,
            prob90Pct: Number((prediction.prob90 * 100).toFixed(1)),
            ci90Pct: prediction.ci90.map((v) => Number((v * 100).toFixed(1))),
            stayProb90Pct: Number((prediction.stayProb90 * 100).toFixed(1)),
            mostLikelyWindow: prediction.windowProbs?.mostLikelyWindow ?? null,
          },
          topContributors: prediction.topDrivers.map((d) => ({
            factor: d.displayName,
            value: d.userValueLabel,
            direction: d.direction,
            logOddsEffect: Number(d.logOddsContribution.toFixed(3)),
          })),
          interventions: prediction.interventions,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Failed to generate AI explanation.');
      }
      setAiExplanation(data);
    } catch (err) {
      setAiError(err instanceof Error ? err.message : 'Unable to reach AI explanation service.');
    } finally {
      setAiLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Governance & Hypothetical Demonstration Banner */}
      <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-4 sm:p-5 flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div className="flex items-start gap-3">
          <div className="w-9 h-9 rounded-lg bg-[#FFF0E5] dark:bg-[#FF6B00]/15 flex items-center justify-center text-[#FF6B00] shrink-0">
            <ShieldCheck className="w-5 h-5" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-[#171717] dark:text-white">
              Hypothetical Employee Attrition Simulator
            </h2>
            <p className="mt-0.5 text-xs text-neutral-600 dark:text-neutral-400">
              Restricted to hypothetical profiles and educational retention planning demonstrations — never for ranking identifiable employees or making adverse employment decisions.
            </p>
          </div>
        </div>

        {/* 3 Preloaded Sample Profiles */}
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {SAMPLE_PROFILES.map((preset) => (
            <button
              key={preset.id}
              type="button"
              onClick={() => loadPreset(preset.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                activePresetId === preset.id
                  ? 'bg-[#FF6B00] text-white border-[#FF6B00]'
                  : 'bg-[#F8F9FC] dark:bg-[#222226] text-neutral-700 dark:text-neutral-200 border-neutral-200 dark:border-neutral-700 hover:border-[#FF6B00]'
              }`}
              title={preset.subtitle}
            >
              {preset.title}
            </button>
          ))}
        </div>
      </section>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left Column: Hypothetical Profile Input Form */}
        <form
          onSubmit={validateAndPredict}
          className="xl:col-span-6 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5 sm:p-6 space-y-5"
        >
          <div className="flex items-center justify-between pb-3 border-b border-neutral-200 dark:border-neutral-800">
            <div className="flex items-center gap-2">
              <UserCog className="w-4 h-4 text-[#FF6B00]" />
              <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
                Hypothetical Role & Workplace Conditions
              </h3>
            </div>
            {isDirty && (
              <span className="text-xs font-medium text-[#FF6B00]">
                Modified · Click Predict to update
              </span>
            )}
          </div>

          {validationError && (
            <div className="p-3 rounded-lg border border-red-200 dark:border-red-900/50 bg-red-50 dark:bg-red-950/30 text-xs text-red-700 dark:text-red-300 flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>{validationError}</span>
            </div>
          )}

          {/* Categorical Role Context */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3.5">
            <div>
              <label className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1">
                Department
              </label>
              <select
                value={form.Department}
                onChange={(e) => handleDepartmentChange(e.target.value)}
                className="w-full h-10 px-3 text-sm rounded-lg border border-neutral-200 dark:border-neutral-700 bg-[#F8F9FC] dark:bg-[#222226] text-[#171717] dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              >
                {departments.map((d) => (
                  <option key={d} value={d}>
                    {d}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1">
                Job Role
              </label>
              <select
                value={form.Job_Role}
                onChange={(e) => {
                  setActivePresetId('custom');
                  setForm((f) => ({ ...f, Job_Role: e.target.value }));
                }}
                className="w-full h-10 px-3 text-sm rounded-lg border border-neutral-200 dark:border-neutral-700 bg-[#F8F9FC] dark:bg-[#222226] text-[#171717] dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              >
                {rolesForDepartment.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1">
                Work Location
              </label>
              <select
                value={form.Work_Location}
                onChange={(e) => {
                  setActivePresetId('custom');
                  setForm((f) => ({ ...f, Work_Location: e.target.value }));
                }}
                className="w-full h-10 px-3 text-sm rounded-lg border border-neutral-200 dark:border-neutral-700 bg-[#F8F9FC] dark:bg-[#222226] text-[#171717] dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              >
                {locations.map((l) => (
                  <option key={l} value={l}>
                    {l}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1">
                Shift Pattern
              </label>
              <select
                value={form.Shift_Pattern}
                onChange={(e) => {
                  setActivePresetId('custom');
                  setForm((f) => ({ ...f, Shift_Pattern: e.target.value }));
                }}
                className="w-full h-10 px-3 text-sm rounded-lg border border-neutral-200 dark:border-neutral-700 bg-[#F8F9FC] dark:bg-[#222226] text-[#171717] dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              >
                {shifts.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Numeric Compensation, Tenure, Overtime & Progression */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5">
            <div>
              <label className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1">
                Annual Salary (CAD)
              </label>
              <input
                type="number"
                min={30000}
                max={400000}
                step={1000}
                value={form.Annual_Salary_CAD}
                onChange={(e) => {
                  setActivePresetId('custom');
                  setForm((f) => ({ ...f, Annual_Salary_CAD: Number(e.target.value) }));
                }}
                className="w-full h-10 px-3 font-mono text-sm tabular-nums rounded-lg border border-neutral-200 dark:border-neutral-700 bg-[#F8F9FC] dark:bg-[#222226] text-[#171717] dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1">
                Tenure (Months)
              </label>
              <input
                type="number"
                min={0}
                max={600}
                value={form.Tenure_Months}
                onChange={(e) => {
                  setActivePresetId('custom');
                  setForm((f) => ({ ...f, Tenure_Months: Number(e.target.value) }));
                }}
                className="w-full h-10 px-3 font-mono text-sm tabular-nums rounded-lg border border-neutral-200 dark:border-neutral-700 bg-[#F8F9FC] dark:bg-[#222226] text-[#171717] dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1">
                Months Since Promotion
              </label>
              <input
                type="number"
                min={0}
                max={120}
                value={form.Months_Since_Last_Promotion}
                onChange={(e) => {
                  setActivePresetId('custom');
                  setForm((f) => ({ ...f, Months_Since_Last_Promotion: Number(e.target.value) }));
                }}
                className="w-full h-10 px-3 font-mono text-sm tabular-nums rounded-lg border border-neutral-200 dark:border-neutral-700 bg-[#F8F9FC] dark:bg-[#222226] text-[#171717] dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              />
            </div>
          </div>

          {/* Sliders: Overtime, Engagement, Training, and 1-5 Workplace Scores */}
          <div className="space-y-4 pt-1">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <div className="flex justify-between text-xs font-medium mb-1">
                  <span className="text-neutral-700 dark:text-neutral-300">Monthly Overtime</span>
                  <span className="font-mono tabular-nums text-[#FF6B00]">
                    {form.Overtime_Hours_Last_30_Days} hrs
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={45}
                  step={1}
                  value={form.Overtime_Hours_Last_30_Days}
                  onChange={(e) => {
                    setActivePresetId('custom');
                    setForm((f) => ({
                      ...f,
                      Overtime_Hours_Last_30_Days: Number(e.target.value),
                    }));
                  }}
                  className="w-full forge-slider bg-neutral-200 dark:bg-neutral-700"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs font-medium mb-1">
                  <span className="text-neutral-700 dark:text-neutral-300">Engagement Score</span>
                  <span className="font-mono tabular-nums text-[#FF6B00]">
                    {form.Engagement_Score} / 100
                  </span>
                </div>
                <input
                  type="range"
                  min={10}
                  max={100}
                  step={1}
                  value={form.Engagement_Score}
                  onChange={(e) => {
                    setActivePresetId('custom');
                    setForm((f) => ({ ...f, Engagement_Score: Number(e.target.value) }));
                  }}
                  className="w-full forge-slider bg-neutral-200 dark:bg-neutral-700"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <div className="flex justify-between text-xs font-medium mb-1">
                  <span className="text-neutral-700 dark:text-neutral-300">Workload Score</span>
                  <span className="font-mono tabular-nums text-[#171717] dark:text-white">
                    {form.Workload_Score} / 5
                  </span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={5}
                  step={1}
                  value={form.Workload_Score}
                  onChange={(e) => {
                    setActivePresetId('custom');
                    setForm((f) => ({ ...f, Workload_Score: Number(e.target.value) }));
                  }}
                  className="w-full forge-slider bg-neutral-200 dark:bg-neutral-700"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs font-medium mb-1">
                  <span className="text-neutral-700 dark:text-neutral-300">Job Satisfaction</span>
                  <span className="font-mono tabular-nums text-[#171717] dark:text-white">
                    {form.Job_Satisfaction_Score} / 5
                  </span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={5}
                  step={1}
                  value={form.Job_Satisfaction_Score}
                  onChange={(e) => {
                    setActivePresetId('custom');
                    setForm((f) => ({ ...f, Job_Satisfaction_Score: Number(e.target.value) }));
                  }}
                  className="w-full forge-slider bg-neutral-200 dark:bg-neutral-700"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs font-medium mb-1">
                  <span className="text-neutral-700 dark:text-neutral-300">Work-Life Balance</span>
                  <span className="font-mono tabular-nums text-[#171717] dark:text-white">
                    {form.Work_Life_Balance_Score} / 5
                  </span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={5}
                  step={1}
                  value={form.Work_Life_Balance_Score}
                  onChange={(e) => {
                    setActivePresetId('custom');
                    setForm((f) => ({ ...f, Work_Life_Balance_Score: Number(e.target.value) }));
                  }}
                  className="w-full forge-slider bg-neutral-200 dark:bg-neutral-700"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs font-medium mb-1">
                  <span className="text-neutral-700 dark:text-neutral-300">Management Support</span>
                  <span className="font-mono tabular-nums text-[#171717] dark:text-white">
                    {form.Manager_Support_Score} / 5
                  </span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={5}
                  step={1}
                  value={form.Manager_Support_Score}
                  onChange={(e) => {
                    setActivePresetId('custom');
                    setForm((f) => ({ ...f, Manager_Support_Score: Number(e.target.value) }));
                  }}
                  className="w-full forge-slider bg-neutral-200 dark:bg-neutral-700"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <div className="flex justify-between text-xs font-medium mb-1">
                  <span className="text-neutral-700 dark:text-neutral-300">
                    Training Hours (90d)
                  </span>
                  <span className="font-mono tabular-nums text-[#171717] dark:text-white">
                    {form.Training_Hours_Last_90_Days} hrs
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={60}
                  step={1}
                  value={form.Training_Hours_Last_90_Days}
                  onChange={(e) => {
                    setActivePresetId('custom');
                    setForm((f) => ({
                      ...f,
                      Training_Hours_Last_90_Days: Number(e.target.value),
                    }));
                  }}
                  className="w-full forge-slider bg-neutral-200 dark:bg-neutral-700"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs font-medium mb-1">
                  <span className="text-neutral-700 dark:text-neutral-300">Performance Rating</span>
                  <span className="font-mono tabular-nums text-[#171717] dark:text-white">
                    {form.Performance_Rating} / 5
                  </span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={5}
                  step={1}
                  value={form.Performance_Rating}
                  onChange={(e) => {
                    setActivePresetId('custom');
                    setForm((f) => ({ ...f, Performance_Rating: Number(e.target.value) }));
                  }}
                  className="w-full forge-slider bg-neutral-200 dark:bg-neutral-700"
                />
              </div>
            </div>
          </div>

          {/* Transparent Editable Model Defaults */}
          <div className="pt-3 border-t border-neutral-200 dark:border-neutral-800">
            <p className="text-xs font-medium text-neutral-500 dark:text-neutral-400 mb-2.5">
              Additional Model Feature Defaults (Transparent & Editable)
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div>
                <label className="block text-[11px] text-neutral-500 dark:text-neutral-400 mb-1">
                  Work Arrangement
                </label>
                <select
                  value={form.Work_Arrangement}
                  onChange={(e) => {
                    setActivePresetId('custom');
                    setForm((f) => ({ ...f, Work_Arrangement: e.target.value }));
                  }}
                  className="w-full h-9 px-2.5 text-xs rounded-lg border border-neutral-200 dark:border-neutral-700 bg-[#F8F9FC] dark:bg-[#222226] text-[#171717] dark:text-neutral-100"
                >
                  {arrangements.map((a) => (
                    <option key={a} value={a}>
                      {a}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-[11px] text-neutral-500 dark:text-neutral-400 mb-1">
                  Employment Type
                </label>
                <select
                  value={form.Employment_Type}
                  onChange={(e) => {
                    setActivePresetId('custom');
                    setForm((f) => ({ ...f, Employment_Type: e.target.value }));
                  }}
                  className="w-full h-9 px-2.5 text-xs rounded-lg border border-neutral-200 dark:border-neutral-700 bg-[#F8F9FC] dark:bg-[#222226] text-[#171717] dark:text-neutral-100"
                >
                  {employmentTypes.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-[11px] text-neutral-500 dark:text-neutral-400 mb-1">
                  Absence Days (90d)
                </label>
                <input
                  type="number"
                  min={0}
                  max={30}
                  value={form.Absence_Days_Last_90_Days}
                  onChange={(e) => {
                    setActivePresetId('custom');
                    setForm((f) => ({ ...f, Absence_Days_Last_90_Days: Number(e.target.value) }));
                  }}
                  className="w-full h-9 px-2.5 font-mono text-xs tabular-nums rounded-lg border border-neutral-200 dark:border-neutral-700 bg-[#F8F9FC] dark:bg-[#222226] text-[#171717] dark:text-neutral-100"
                />
              </div>
            </div>
          </div>

          <button
            type="submit"
            className="w-full py-3 px-5 rounded-xl bg-[#FF6B00] hover:bg-[#E55F00] text-white font-semibold text-sm flex items-center justify-center gap-2 transition-colors shadow-sm cursor-pointer"
          >
            <Play className="w-4 h-4 fill-current" />
            Predict Employee Attrition
          </button>
        </form>

        {/* Right Column: Prediction Output, Timeline, Drivers & AI Explanation */}
        <div className="xl:col-span-6 space-y-6">
          {/* Gauge + Cumulative Forecast Horizons */}
          <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5 sm:p-6">
            <div className="flex flex-col sm:flex-row items-center gap-6">
              <div className="shrink-0">
                <AnimatedGauge
                  probability={prediction.prob90}
                  ciLow={prediction.ci90[0]}
                  ciHigh={prediction.ci90[1]}
                />
              </div>

              <div className="flex-1 w-full space-y-3">
                <div>
                  <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
                    Multi-Horizon Retention Outlook
                  </h3>
                  <p className="text-xs text-neutral-500 dark:text-neutral-400">
                    {predictedProfile.Job_Role} · {predictedProfile.Department} · {predictedProfile.Work_Location}
                  </p>
                </div>

                <div className="space-y-2">
                  {[
                    { label: '30-Day Horizon', leave: prediction.prob30, stay: prediction.stayProb30 },
                    { label: '60-Day Horizon', leave: prediction.prob60, stay: prediction.stayProb60 },
                    { label: '90-Day Horizon', leave: prediction.prob90, stay: prediction.stayProb90 },
                  ].map((row) => (
                    <div
                      key={row.label}
                      className="p-2.5 rounded-lg bg-[#F8F9FC] dark:bg-[#202024] border border-neutral-200/80 dark:border-neutral-800"
                    >
                      <div className="flex items-center justify-between text-xs mb-1">
                        <span className="font-medium text-[#171717] dark:text-neutral-200">
                          {row.label}
                        </span>
                        {row.leave !== null && row.stay !== null ? (
                          <span className="font-mono tabular-nums text-neutral-600 dark:text-neutral-300">
                            Resign: <strong className="text-[#FF6B00]">{(row.leave * 100).toFixed(1)}%</strong> · Retain:{' '}
                            <strong className="text-emerald-600 dark:text-emerald-400">
                              {(row.stay * 100).toFixed(1)}%
                            </strong>
                          </span>
                        ) : (
                          <span className="text-neutral-400">Horizon unsupported</span>
                        )}
                      </div>
                      {row.leave !== null && (
                        <div className="w-full h-2 rounded-full bg-emerald-500/20 overflow-hidden flex">
                          <div
                            className="h-full bg-[#FF6B00] transition-all duration-500"
                            style={{ width: `${Math.min(100, row.leave * 100)}%` }}
                          />
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Incremental Resignation Time Window Timeline */}
            {prediction.windowProbs && (
              <div className="mt-5 pt-4 border-t border-neutral-200 dark:border-neutral-800">
                <div className="flex items-start justify-between gap-3 mb-2">
                  <div className="flex items-center gap-2">
                    <CalendarClock className="w-4 h-4 text-[#FF6B00]" />
                    <span className="text-xs font-semibold text-[#171717] dark:text-white">
                      Estimated Horizon Time-Window Distribution
                    </span>
                  </div>
                  <span className="text-xs font-medium text-[#FF6B00] dark:text-[#FF8C42] text-right">
                    {prediction.windowProbs.mostLikelyWindow}
                  </span>
                </div>

                <div className="h-44">
                  <PlotlyChart
                    isDark={isDark}
                    className="h-full"
                    data={[
                      {
                        type: 'bar',
                        x: ['Days 1–30', 'Days 31–60', 'Days 61–90', 'Retained (>90d)'],
                        y: [
                          Number((prediction.windowProbs.days0to30 * 100).toFixed(1)),
                          Number((prediction.windowProbs.days31to60 * 100).toFixed(1)),
                          Number((prediction.windowProbs.days61to90 * 100).toFixed(1)),
                          Number((prediction.windowProbs.beyond90 * 100).toFixed(1)),
                        ],
                        text: [
                          `${(prediction.windowProbs.days0to30 * 100).toFixed(1)}%`,
                          `${(prediction.windowProbs.days31to60 * 100).toFixed(1)}%`,
                          `${(prediction.windowProbs.days61to90 * 100).toFixed(1)}%`,
                          `${(prediction.windowProbs.beyond90 * 100).toFixed(1)}%`,
                        ],
                        textposition: 'outside',
                        marker: {
                          color: [
                            CHART_COLORS.rose,
                            CHART_COLORS.orange,
                            CHART_COLORS.amber,
                            CHART_COLORS.emerald,
                          ],
                        },
                      },
                    ]}
                    layout={{
                      margin: { t: 18, r: 16, b: 36, l: 42 },
                      yaxis: { title: { text: 'Probability (%)' }, range: [0, 112] },
                    }}
                  />
                </div>
                <p className="text-[11px] text-neutral-500 dark:text-neutral-400">
                  Window shares are computed from differences between cumulative 30, 60, and 90-day model probabilities (no exact resignation date is fabricated).
                  {prediction.windowProbs.monotonicityAdjusted &&
                    ' Monotonicity bounding applied across independent horizon classifiers.'}
                </p>
              </div>
            )}
          </section>

          {/* Local Drivers & Supportive Interventions */}
          <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5 space-y-5">
            <div>
              <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
                Main Workplace Factors Influencing This Prediction
              </h3>
              <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
                Top local log-odds contributions from the trained 90-day model
              </p>

              <div className="mt-3 space-y-2">
                {prediction.topDrivers.map((d) => (
                  <div
                    key={d.featureName}
                    className="flex items-center justify-between gap-3 px-3 py-2 rounded-lg bg-[#F8F9FC] dark:bg-[#202024]"
                  >
                    <div className="min-w-0">
                      <p className="text-xs font-medium text-[#171717] dark:text-neutral-200 truncate">
                        {d.displayName}
                      </p>
                      <p className="text-[11px] font-mono text-neutral-500 dark:text-neutral-400">
                        Input: {d.userValueLabel}
                      </p>
                    </div>
                    <span
                      className={`text-xs font-mono font-semibold tabular-nums shrink-0 ${
                        d.direction === 'increases_risk'
                          ? 'text-[#FF6B00] dark:text-[#FF8C42]'
                          : 'text-emerald-600 dark:text-emerald-400'
                      }`}
                    >
                      {d.logOddsContribution >= 0 ? '+' : ''}
                      {d.logOddsContribution.toFixed(2)} log-odds
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div className="pt-4 border-t border-neutral-200 dark:border-neutral-800">
              <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
                Recommended Supportive Retention Interventions
              </h3>
              <div className="mt-3 space-y-2.5">
                {prediction.interventions.map((item, idx) => (
                  <div
                    key={idx}
                    className="p-3 rounded-lg bg-[#F8F9FC] dark:bg-[#202024] border border-neutral-200/80 dark:border-neutral-800"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-[#171717] dark:text-white flex items-center gap-1.5">
                        <CheckCircle2 className="w-3.5 h-3.5 text-[#FF6B00]" />
                        {item.title}
                      </span>
                      <span className="text-[11px] font-medium text-neutral-500 dark:text-neutral-400">
                        {item.priority} Priority
                      </span>
                    </div>
                    <p className="mt-1 text-xs text-neutral-600 dark:text-neutral-400">{item.detail}</p>
                  </div>
                ))}
              </div>
            </div>
          </section>

          {/* Gemini Plain-Business-Language Explanation */}
          <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <div className="w-8 h-8 rounded-lg bg-[#FFF0E5] dark:bg-[#FF6B00]/15 flex items-center justify-center text-[#FF6B00]">
                  <BrainCircuit className="w-4 h-4" />
                </div>
                <div>
                  <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
                    AI Plain-Business Explanation
                  </h3>
                  <p className="text-xs text-neutral-500 dark:text-neutral-400">
                    Translate model probabilities into executive retention guidance
                  </p>
                </div>
              </div>

              <button
                type="button"
                onClick={requestAIExplanation}
                disabled={aiLoading}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold rounded-lg bg-[#171717] dark:bg-white text-white dark:text-[#171717] hover:opacity-90 disabled:opacity-60 transition-opacity whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Sparkles className="w-3.5 h-3.5" />
                {aiLoading ? 'Explaining...' : aiExplanation ? 'Refresh Explanation' : 'Explain with AI'}
              </button>
            </div>

            {aiError && (
              <div className="mt-3 p-3 rounded-lg border border-red-200 dark:border-red-900/50 bg-red-50 dark:bg-red-950/30 text-xs text-red-700 dark:text-red-300">
                {aiError}
              </div>
            )}

            {aiExplanation && (
              <div className="mt-4 pt-4 border-t border-neutral-200 dark:border-neutral-800 space-y-3 text-xs leading-relaxed text-neutral-700 dark:text-neutral-300">
                <p>{aiExplanation.summary}</p>
                <p>
                  <strong className="text-[#171717] dark:text-white">Key Drivers: </strong>
                  {aiExplanation.driverNarrative}
                </p>
                <div>
                  <strong className="text-[#171717] dark:text-white">Supportive Actions:</strong>
                  <ul className="mt-1.5 space-y-1">
                    {aiExplanation.recommendedActions.map((act, idx) => (
                      <li key={idx} className="flex items-start gap-2">
                        <span className="mt-1.5 w-1.5 h-1.5 rounded-full bg-[#FF6B00] shrink-0" />
                        <span>{act}</span>
                      </li>
                    ))}
                  </ul>
                </div>
                <p className="text-[11px] text-neutral-500 dark:text-neutral-400 pt-2 border-t border-neutral-100 dark:border-neutral-800">
                  {aiExplanation.uncertaintyNote}
                </p>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
};
