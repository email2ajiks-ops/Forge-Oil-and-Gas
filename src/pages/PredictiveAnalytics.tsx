import React, { useMemo, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Info,
  Layers,
  RotateCcw,
  SlidersHorizontal,
  TrendingDown,
} from 'lucide-react';
import { CHART_COLORS, PlotlyChart } from '../components/PlotlyChart';
import {
  AttritionModelBundle,
  computeProbabilitySurface,
  predictWorkforce,
  summarizeWorkforcePredictions,
} from '../ml/attritionEngine';
import { WhatIfAdjustments, WorkforceDataset } from '../types/workforce';
import { formatCAD, formatPercent } from '../utils/formatters';

interface PredictiveAnalyticsProps {
  dataset: WorkforceDataset;
  modelBundle: AttritionModelBundle;
  isDark: boolean;
}

const DEFAULT_WHATIF: WhatIfAdjustments = {
  salaryIncreasePct: 0,
  overtimeReductionHours: 0,
  satisfactionBoost: 0,
  workloadReduction: 0,
  managerSupportBoost: 0,
};

export const PredictiveAnalytics: React.FC<PredictiveAnalyticsProps> = ({
  dataset,
  modelBundle,
  isDark,
}) => {
  const [perfExpanded, setPerfExpanded] = useState(false);
  const [surfaceMode, setSurfaceMode] = useState<'3d' | '2d'>('3d');
  const [whatIf, setWhatIf] = useState<WhatIfAdjustments>(DEFAULT_WHATIF);

  // Baseline workforce inference
  const baselinePreds = useMemo(
    () => predictWorkforce(dataset.current, modelBundle),
    [dataset.current, modelBundle],
  );
  const baselineSummary = useMemo(
    () => summarizeWorkforcePredictions(baselinePreds),
    [baselinePreds],
  );

  // Simulated What-If workforce inference
  const hasSimulationChanges =
    whatIf.salaryIncreasePct > 0 ||
    whatIf.overtimeReductionHours > 0 ||
    whatIf.satisfactionBoost > 0 ||
    whatIf.workloadReduction > 0 ||
    whatIf.managerSupportBoost > 0;

  const simulatedPreds = useMemo(
    () =>
      hasSimulationChanges
        ? predictWorkforce(dataset.current, modelBundle, whatIf)
        : baselinePreds,
    [dataset.current, modelBundle, whatIf, hasSimulationChanges, baselinePreds],
  );
  const simulatedSummary = useMemo(
    () => (hasSimulationChanges ? summarizeWorkforcePredictions(simulatedPreds) : baselineSummary),
    [hasSimulationChanges, simulatedPreds, baselineSummary],
  );

  // Departmental forecast breakdown (Baseline vs Simulated)
  const departmentForecasts = useMemo(() => {
    const depts = Array.from(new Set(dataset.current.map((r) => r.Department))).sort();
    return depts
      .map((dept) => {
        const baseGroup = baselinePreds.filter((p) => p.department === dept);
        const simGroup = simulatedPreds.filter((p) => p.department === dept);
        const headcount = baseGroup.length;
        const base90 = baseGroup.reduce((a, p) => a + p.prob90, 0);
        const base60 = baseGroup.every((p) => p.prob60 !== null)
          ? baseGroup.reduce((a, p) => a + (p.prob60 ?? 0), 0)
          : null;
        const base30 = baseGroup.every((p) => p.prob30 !== null)
          ? baseGroup.reduce((a, p) => a + (p.prob30 ?? 0), 0)
          : null;
        const baseCost90 = baseGroup.reduce((a, p) => a + p.prob90 * p.replacementCostCAD, 0);
        const sim90 = simGroup.reduce((a, p) => a + p.prob90, 0);
        const simCost90 = simGroup.reduce((a, p) => a + p.prob90 * p.replacementCostCAD, 0);

        return {
          dept,
          headcount,
          base30,
          base60,
          base90,
          baseRate90: headcount > 0 ? (base90 / headcount) * 100 : 0,
          baseCost90,
          sim90,
          simCost90,
        };
      })
      .sort((a, b) => b.base90 - a.base90);
  }, [dataset.current, baselinePreds, simulatedPreds]);

  // 3D Probability Surface from actual model inference
  const surfaceData = useMemo(() => computeProbabilitySurface(modelBundle), [modelBundle]);

  // Top key factors from 90-day logistic regression
  const topFactors = useMemo(() => modelBundle.featureWeights90.slice(0, 12), [modelBundle]);

  const horizonModels = [modelBundle.model30.metrics, modelBundle.model60.metrics, modelBundle.model90.metrics];

  const departuresDelta90 = simulatedSummary.expected90 - baselineSummary.expected90;
  const costDelta90 = simulatedSummary.cost90 - baselineSummary.cost90;

  return (
    <div className="space-y-6">
      {/* Primary Executive Forecast Banner */}
      <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5 sm:p-6">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div>
            <h2 className="text-lg font-bold text-[#171717] dark:text-white">
              Workforce Attrition Forecast: How Many More Employees Are Likely to Leave?
            </h2>
            <p className="mt-1 text-xs text-neutral-500 dark:text-neutral-400">
              Probabilities summed across all {dataset.current.length} active employees (1 December 2026 snapshot) using chronologically trained TensorFlow.js logistic regression models
            </p>
          </div>
          <div className="text-xs font-mono tabular-nums text-neutral-500 dark:text-neutral-400 shrink-0">
            Active Base: {dataset.current.length} employees
          </div>
        </div>

        <div className="mt-5 grid grid-cols-1 md:grid-cols-3 gap-4">
          {/* 30-Day Horizon */}
          <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-[#F8F9FC] dark:bg-[#202024] p-4">
            <div className="flex items-center justify-between text-xs text-neutral-500 dark:text-neutral-400">
              <span className="font-medium">Next 30 Days</span>
              <span className="font-mono">Horizon Model (30d)</span>
            </div>
            {baselineSummary.expected30 !== null && baselineSummary.ci30 !== null ? (
              <>
                <p className="mt-2 font-mono text-2xl font-bold tabular-nums text-[#171717] dark:text-white">
                  {baselineSummary.expected30.toFixed(1)}{' '}
                  <span className="text-sm font-normal text-neutral-500 dark:text-neutral-400">
                    expected exits
                  </span>
                </p>
                <p className="mt-1 text-xs font-mono tabular-nums text-neutral-500 dark:text-neutral-400">
                  95% CI: {baselineSummary.ci30[0].toFixed(1)} – {baselineSummary.ci30[1].toFixed(1)} employees
                </p>
                <p className="mt-2 pt-2 border-t border-neutral-200 dark:border-neutral-700 text-xs font-mono tabular-nums text-[#FF6B00] dark:text-[#FF8C42] font-semibold">
                  Exposure: {formatCAD(baselineSummary.cost30 ?? 0)}
                </p>
              </>
            ) : (
              <p className="mt-3 text-xs text-neutral-500 dark:text-neutral-400">
                {modelBundle.model30.unsupportedReason ?? '30-day horizon not supported by current dataset.'}
              </p>
            )}
          </div>

          {/* 60-Day Horizon */}
          <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-[#F8F9FC] dark:bg-[#202024] p-4">
            <div className="flex items-center justify-between text-xs text-neutral-500 dark:text-neutral-400">
              <span className="font-medium">Next 60 Days (Cumulative)</span>
              <span className="font-mono">Horizon Model (60d)</span>
            </div>
            {baselineSummary.expected60 !== null && baselineSummary.ci60 !== null ? (
              <>
                <p className="mt-2 font-mono text-2xl font-bold tabular-nums text-[#171717] dark:text-white">
                  {baselineSummary.expected60.toFixed(1)}{' '}
                  <span className="text-sm font-normal text-neutral-500 dark:text-neutral-400">
                    expected exits
                  </span>
                </p>
                <p className="mt-1 text-xs font-mono tabular-nums text-neutral-500 dark:text-neutral-400">
                  95% CI: {baselineSummary.ci60[0].toFixed(1)} – {baselineSummary.ci60[1].toFixed(1)} employees
                </p>
                <p className="mt-2 pt-2 border-t border-neutral-200 dark:border-neutral-700 text-xs font-mono tabular-nums text-[#FF6B00] dark:text-[#FF8C42] font-semibold">
                  Exposure: {formatCAD(baselineSummary.cost60 ?? 0)}
                </p>
              </>
            ) : (
              <p className="mt-3 text-xs text-neutral-500 dark:text-neutral-400">
                {modelBundle.model60.unsupportedReason ?? '60-day horizon not supported by current dataset.'}
              </p>
            )}
          </div>

          {/* 90-Day Horizon */}
          <div className="rounded-xl border border-[#FF6B00]/40 bg-[#FFF0E5]/55 dark:bg-[#FF6B00]/10 p-4">
            <div className="flex items-center justify-between text-xs text-neutral-600 dark:text-neutral-300">
              <span className="font-semibold text-[#FF6B00] dark:text-[#FF8C42]">
                Next 90 Days (Cumulative)
              </span>
              <span className="font-mono">Primary Model (90d)</span>
            </div>
            <p className="mt-2 font-mono text-2xl font-bold tabular-nums text-[#171717] dark:text-white">
              {baselineSummary.expected90.toFixed(1)}{' '}
              <span className="text-sm font-normal text-neutral-600 dark:text-neutral-300">
                expected exits ({((baselineSummary.expected90 / Math.max(1, dataset.current.length)) * 100).toFixed(1)}%)
              </span>
            </p>
            <p className="mt-1 text-xs font-mono tabular-nums text-neutral-600 dark:text-neutral-400">
              95% CI: {baselineSummary.ci90[0].toFixed(1)} – {baselineSummary.ci90[1].toFixed(1)} employees
            </p>
            <p className="mt-2 pt-2 border-t border-[#FF6B00]/20 text-xs font-mono tabular-nums text-[#FF6B00] dark:text-[#FF8C42] font-semibold">
              Exposure: {formatCAD(baselineSummary.cost90)}
            </p>
          </div>
        </div>
      </section>

      {/* Collapsible Model Performance Section */}
      <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717]">
        <button
          type="button"
          onClick={() => setPerfExpanded((v) => !v)}
          className="w-full flex items-center justify-between p-4 sm:px-6 text-left hover:bg-neutral-50 dark:hover:bg-neutral-800/40 rounded-xl transition-colors cursor-pointer"
        >
          <div>
            <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
              Model Validation, Chronological Split & Performance Metrics
            </h3>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              90-day test ROC-AUC: {(modelBundle.model90.metrics.rocAuc * 100).toFixed(1)}% · Accuracy:{' '}
              {formatPercent(modelBundle.model90.metrics.accuracy)} · Trained on earliest 80% historical snapshots, evaluated on latest 20%
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs font-medium text-[#FF6B00] shrink-0">
            <span>{perfExpanded ? 'Hide Details' : 'Inspect Metrics'}</span>
            {perfExpanded ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
          </div>
        </button>

        {perfExpanded && (
          <div className="px-4 sm:px-6 pb-5 pt-2 border-t border-neutral-200 dark:border-neutral-800 space-y-4">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs sm:text-sm">
                <thead>
                  <tr className="border-b border-neutral-200 dark:border-neutral-800 text-xs text-neutral-500 dark:text-neutral-400">
                    <th className="py-2 pr-4 font-medium">Model Horizon</th>
                    <th className="py-2 pr-4 font-medium">Train Split (80%)</th>
                    <th className="py-2 pr-4 font-medium">Test Split (20%)</th>
                    <th className="py-2 pr-4 font-medium text-right">Accuracy</th>
                    <th className="py-2 pr-4 font-medium text-right">Precision</th>
                    <th className="py-2 pr-4 font-medium text-right">Recall</th>
                    <th className="py-2 pr-4 font-medium text-right">F1 Score</th>
                    <th className="py-2 font-medium text-right">ROC-AUC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-100 dark:divide-neutral-800">
                  {horizonModels.map((m) => (
                    <tr key={m.horizonDays}>
                      <td className="py-2.5 pr-4 font-semibold text-[#171717] dark:text-white">
                        {m.horizonDays}-Day Logistic Regression
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-neutral-600 dark:text-neutral-400">
                        n={m.trainCount} ({m.trainPositives} exits) · {m.trainDateRange[0]} to {m.trainDateRange[1]}
                      </td>
                      <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-neutral-600 dark:text-neutral-400">
                        n={m.testCount} ({m.testPositives} exits) · {m.testDateRange[0]} to {m.testDateRange[1]}
                      </td>
                      {m.supported ? (
                        <>
                          <td className="py-2.5 pr-4 font-mono text-right tabular-nums">
                            {formatPercent(m.accuracy)}
                          </td>
                          <td className="py-2.5 pr-4 font-mono text-right tabular-nums">
                            {formatPercent(m.precision)}
                          </td>
                          <td className="py-2.5 pr-4 font-mono text-right tabular-nums">
                            {formatPercent(m.recall)}
                          </td>
                          <td className="py-2.5 pr-4 font-mono text-right tabular-nums">
                            {formatPercent(m.f1)}
                          </td>
                          <td className="py-2.5 font-mono text-right tabular-nums font-semibold text-[#FF6B00]">
                            {m.rocAuc.toFixed(3)}
                          </td>
                        </>
                      ) : (
                        <td colSpan={5} className="py-2.5 text-xs text-neutral-500">
                          Unsupported: {m.unsupportedReason}
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="p-3 rounded-lg bg-[#F8F9FC] dark:bg-[#202024] text-xs text-neutral-600 dark:text-neutral-400 space-y-1">
              <p>
                <strong className="text-[#171717] dark:text-neutral-200">Leakage & Fairness Guardrails:</strong>{' '}
                Missing-value medians/modes, numerical standard scalers, and one-hot encoders are fitted strictly on the chronological training partition. Identifiers, exit dates, employment status, replacement cost, and protected attributes are excluded from features.
              </p>
              <p>
                <strong className="text-[#171717] dark:text-neutral-200">Limitations:</strong>{' '}
                Logistic regression estimates linear log-odds associations from synthetic historical records; individual uncertainty intervals reflect parameter covariance (Delta Method) plus Bernoulli variance, and do not capture external labor market shocks.
              </p>
            </div>
          </div>
        )}
      </section>

      {/* Departmental Forecasts & Key Feature Drivers */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="xl:col-span-7 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
            Forecasted 90-Day Departures & Financial Exposure by Department
          </h3>
          <p className="mt-0.5 text-xs text-neutral-500 dark:text-neutral-400">
            Expected headcount departures and CAD replacement cost exposure across active departments
          </p>

          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs sm:text-sm">
              <thead>
                <tr className="border-b border-neutral-200 dark:border-neutral-800 text-xs text-neutral-500 dark:text-neutral-400">
                  <th className="py-2 pr-3 font-medium">Department</th>
                  <th className="py-2 pr-3 font-medium text-right">Active</th>
                  <th className="py-2 pr-3 font-medium text-right">30d</th>
                  <th className="py-2 pr-3 font-medium text-right">60d</th>
                  <th className="py-2 pr-3 font-medium text-right">90d</th>
                  <th className="py-2 pr-3 font-medium text-right">90d Rate</th>
                  <th className="py-2 font-medium text-right">90d Cost Exposure</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-100 dark:divide-neutral-800/70">
                {departmentForecasts.map((d) => (
                  <tr key={d.dept} className="hover:bg-neutral-50 dark:hover:bg-neutral-800/40">
                    <td className="py-2.5 pr-3 font-medium text-[#171717] dark:text-neutral-200">
                      {d.dept}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-right tabular-nums text-neutral-600 dark:text-neutral-300">
                      {d.headcount}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-right tabular-nums text-neutral-600 dark:text-neutral-400">
                      {d.base30 !== null ? d.base30.toFixed(1) : '—'}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-right tabular-nums text-neutral-600 dark:text-neutral-400">
                      {d.base60 !== null ? d.base60.toFixed(1) : '—'}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-right tabular-nums font-semibold text-[#FF6B00] dark:text-[#FF8C42]">
                      {d.base90.toFixed(1)}
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-right tabular-nums text-neutral-700 dark:text-neutral-300">
                      {d.baseRate90.toFixed(1)}%
                    </td>
                    <td className="py-2.5 font-mono text-right tabular-nums text-[#171717] dark:text-neutral-200">
                      {formatCAD(d.baseCost90)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="xl:col-span-5 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
            Key Model Factors Associated with Attrition (90-Day)
          </h3>
          <p className="mt-0.5 text-xs text-neutral-500 dark:text-neutral-400">
            Standardized log-odds weights (orange = higher risk, emerald = protective retention association)
          </p>
          <div className="mt-2 h-80">
            <PlotlyChart
              isDark={isDark}
              className="h-full"
              data={[
                {
                  type: 'bar',
                  orientation: 'h',
                  y: [...topFactors].reverse().map((f) => f.displayName),
                  x: [...topFactors].reverse().map((f) => Number(f.coefficient.toFixed(3))),
                  customdata: [...topFactors].reverse().map((f) => f.oddsRatio.toFixed(2)),
                  hovertemplate:
                    '%{y}<br>Log-Odds Weight: %{x:.3f}<br>Odds Ratio: %{customdata}x<extra></extra>',
                  marker: {
                    color: [...topFactors]
                      .reverse()
                      .map((f) =>
                        f.direction === 'risk' ? CHART_COLORS.orange : CHART_COLORS.emerald,
                      ),
                  },
                },
              ]}
              layout={{
                margin: { t: 10, r: 22, b: 40, l: 165 },
                xaxis: { title: { text: 'Standardized Coefficient (β)' }, zeroline: true },
                yaxis: { automargin: true },
              }}
            />
          </div>
        </div>
      </section>

      {/* Interactive 3D Probability Surface + 2D Alternative */}
      <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5 sm:p-6">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h3 className="text-base font-semibold text-[#171717] dark:text-white">
              Interactive 3D Attrition Probability Surface (Overtime × Job Satisfaction)
            </h3>
            <p className="mt-0.5 text-xs text-neutral-500 dark:text-neutral-400">
              Evaluated from actual 90-day model inference holding a representative active profile constant ({modelBundle.representativeProfile.Department} · {modelBundle.representativeProfile.Work_Location} · ${modelBundle.representativeProfile.Annual_Salary_CAD.toLocaleString('en-CA')} CAD · Workload {modelBundle.representativeProfile.Workload_Score}/5)
            </p>
          </div>

          <div className="inline-flex items-center p-1 rounded-lg bg-[#F8F9FC] dark:bg-[#222226] border border-neutral-200 dark:border-neutral-700 self-start shrink-0">
            <button
              type="button"
              onClick={() => setSurfaceMode('3d')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                surfaceMode === '3d'
                  ? 'bg-[#FF6B00] text-white'
                  : 'text-neutral-600 dark:text-neutral-300 hover:text-[#171717] dark:hover:text-white'
              }`}
            >
              <Layers className="w-3.5 h-3.5" />
              3D Surface
            </button>
            <button
              type="button"
              onClick={() => setSurfaceMode('2d')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                surfaceMode === '2d'
                  ? 'bg-[#FF6B00] text-white'
                  : 'text-neutral-600 dark:text-neutral-300 hover:text-[#171717] dark:hover:text-white'
              }`}
            >
              2D Contour Alternative
            </button>
          </div>
        </div>

        <div className="mt-4 h-[440px]">
          {surfaceMode === '3d' ? (
            <PlotlyChart
              isDark={isDark}
              className="h-full"
              data={[
                {
                  type: 'surface',
                  x: surfaceData.xOvertime,
                  y: surfaceData.ySatisfaction,
                  z: surfaceData.zProbabilityPct,
                  colorscale: [
                    [0, '#10B981'],
                    [0.35, '#FACC15'],
                    [0.7, '#FF6B00'],
                    [1, '#EF4444'],
                  ],
                  colorbar: {
                    title: { text: 'Prob (%)' },
                    thickness: 14,
                    tickfont: { color: isDark ? '#E5E7EB' : '#171717' },
                  },
                  hovertemplate:
                    'Overtime: %{x} hrs/mo<br>Satisfaction: %{y}/5<br>90d Attrition Prob: %{z:.1f}%<extra></extra>',
                },
              ]}
              layout={{
                margin: { t: 10, r: 10, b: 10, l: 10 },
                scene: {
                  xaxis: {
                    title: { text: 'Monthly Overtime (hrs)' },
                    gridcolor: isDark ? 'rgba(255,255,255,0.12)' : 'rgba(0,0,0,0.1)',
                  },
                  yaxis: {
                    title: { text: 'Job Satisfaction (1–5)' },
                    gridcolor: isDark ? 'rgba(255,255,255,0.12)' : 'rgba(0,0,0,0.1)',
                  },
                  zaxis: {
                    title: { text: '90-Day Prob (%)' },
                    range: [0, 100],
                    gridcolor: isDark ? 'rgba(255,255,255,0.12)' : 'rgba(0,0,0,0.1)',
                  },
                  camera: { eye: { x: 1.55, y: -1.65, z: 0.95 } },
                },
              }}
            />
          ) : (
            <PlotlyChart
              isDark={isDark}
              className="h-full"
              data={[
                {
                  type: 'contour',
                  x: surfaceData.xOvertime,
                  y: surfaceData.ySatisfaction,
                  z: surfaceData.zProbabilityPct,
                  colorscale: [
                    [0, '#10B981'],
                    [0.35, '#FACC15'],
                    [0.7, '#FF6B00'],
                    [1, '#EF4444'],
                  ],
                  contours: {
                    coloring: 'heatmap',
                    showlabels: true,
                    labelfont: { size: 11, color: '#FFFFFF' },
                  },
                  colorbar: { title: { text: 'Prob (%)' }, thickness: 14 },
                  hovertemplate:
                    'Overtime: %{x} hrs/mo<br>Satisfaction: %{y}/5<br>90d Attrition Prob: %{z:.1f}%<extra></extra>',
                },
              ]}
              layout={{
                margin: { t: 20, r: 30, b: 50, l: 60 },
                xaxis: { title: { text: 'Monthly Overtime Hours (Last 30 Days)' } },
                yaxis: { title: { text: 'Job Satisfaction Score (1–5)' } },
              }}
            />
          )}
        </div>
      </section>

      {/* What-If Prescriptive Analysis */}
      <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5 sm:p-6">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-4 border-b border-neutral-200 dark:border-neutral-800">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-lg bg-[#FFF0E5] dark:bg-[#FF6B00]/15 flex items-center justify-center text-[#FF6B00]">
              <SlidersHorizontal className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-base font-semibold text-[#171717] dark:text-white">
                Prescriptive What-If Retention Scenario Simulator
              </h3>
              <p className="text-xs text-neutral-500 dark:text-neutral-400">
                Adjust workforce levers to recalculate expected departures and CAD exposure across all {dataset.current.length} active employees
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setWhatIf(DEFAULT_WHATIF)}
            disabled={!hasSimulationChanges}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-neutral-200 dark:border-neutral-700 text-neutral-700 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-800 disabled:opacity-45 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset Levers
          </button>
        </div>

        <div className="mt-5 grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* 5 Interactive Sliders */}
          <div className="lg:col-span-5 space-y-4">
            <div>
              <div className="flex justify-between text-xs font-medium mb-1.5">
                <span className="text-neutral-700 dark:text-neutral-300">Salary Increase (%)</span>
                <span className="font-mono tabular-nums text-[#FF6B00]">
                  +{whatIf.salaryIncreasePct}%
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={25}
                step={1}
                value={whatIf.salaryIncreasePct}
                onChange={(e) =>
                  setWhatIf((w) => ({ ...w, salaryIncreasePct: Number(e.target.value) }))
                }
                className="w-full forge-slider bg-neutral-200 dark:bg-neutral-700"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs font-medium mb-1.5">
                <span className="text-neutral-700 dark:text-neutral-300">
                  Monthly Overtime Reduction (hrs)
                </span>
                <span className="font-mono tabular-nums text-[#FF6B00]">
                  -{whatIf.overtimeReductionHours} hrs/mo
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={20}
                step={1}
                value={whatIf.overtimeReductionHours}
                onChange={(e) =>
                  setWhatIf((w) => ({ ...w, overtimeReductionHours: Number(e.target.value) }))
                }
                className="w-full forge-slider bg-neutral-200 dark:bg-neutral-700"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs font-medium mb-1.5">
                <span className="text-neutral-700 dark:text-neutral-300">
                  Job Satisfaction Improvement (pts)
                </span>
                <span className="font-mono tabular-nums text-[#FF6B00]">
                  +{whatIf.satisfactionBoost.toFixed(1)} / 5.0
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={2}
                step={0.1}
                value={whatIf.satisfactionBoost}
                onChange={(e) =>
                  setWhatIf((w) => ({ ...w, satisfactionBoost: Number(e.target.value) }))
                }
                className="w-full forge-slider bg-neutral-200 dark:bg-neutral-700"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs font-medium mb-1.5">
                <span className="text-neutral-700 dark:text-neutral-300">
                  Workload Score Reduction (pts)
                </span>
                <span className="font-mono tabular-nums text-[#FF6B00]">
                  -{whatIf.workloadReduction.toFixed(1)} pts
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={2}
                step={0.1}
                value={whatIf.workloadReduction}
                onChange={(e) =>
                  setWhatIf((w) => ({ ...w, workloadReduction: Number(e.target.value) }))
                }
                className="w-full forge-slider bg-neutral-200 dark:bg-neutral-700"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs font-medium mb-1.5">
                <span className="text-neutral-700 dark:text-neutral-300">
                  Management Support Improvement (pts)
                </span>
                <span className="font-mono tabular-nums text-[#FF6B00]">
                  +{whatIf.managerSupportBoost.toFixed(1)} / 5.0
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={2}
                step={0.1}
                value={whatIf.managerSupportBoost}
                onChange={(e) =>
                  setWhatIf((w) => ({ ...w, managerSupportBoost: Number(e.target.value) }))
                }
                className="w-full forge-slider bg-neutral-200 dark:bg-neutral-700"
              />
            </div>

            <div className="p-3 rounded-lg bg-[#F8F9FC] dark:bg-[#202024] border border-neutral-200 dark:border-neutral-800 flex items-start gap-2 text-xs text-neutral-600 dark:text-neutral-400">
              <Info className="w-4 h-4 text-[#FF6B00] shrink-0 mt-0.5" />
              <span>
                Scenarios are <strong className="text-[#171717] dark:text-neutral-200">model-based explorations</strong> of historical associations, not guaranteed causal outcomes.
              </span>
            </div>
          </div>

          {/* Comparison Results & Chart */}
          <div className="lg:col-span-7 space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="p-4 rounded-xl bg-[#F8F9FC] dark:bg-[#202024] border border-neutral-200 dark:border-neutral-800">
                <span className="text-xs text-neutral-500 dark:text-neutral-400">
                  90d Expected Departures
                </span>
                <div className="mt-1.5 flex items-baseline gap-2">
                  <span className="font-mono text-xl font-bold tabular-nums text-[#171717] dark:text-white">
                    {simulatedSummary.expected90.toFixed(1)}
                  </span>
                  <span className="font-mono text-xs tabular-nums text-neutral-500 line-through">
                    {baselineSummary.expected90.toFixed(1)}
                  </span>
                </div>
                <p
                  className={`mt-1 text-xs font-mono tabular-nums font-medium ${
                    departuresDelta90 < -0.05
                      ? 'text-emerald-600 dark:text-emerald-400'
                      : 'text-neutral-500 dark:text-neutral-400'
                  }`}
                >
                  {departuresDelta90 >= 0 ? '+' : ''}
                  {departuresDelta90.toFixed(1)} departures vs baseline
                </p>
              </div>

              <div className="p-4 rounded-xl bg-[#F8F9FC] dark:bg-[#202024] border border-neutral-200 dark:border-neutral-800">
                <span className="text-xs text-neutral-500 dark:text-neutral-400">
                  90d Replacement Exposure
                </span>
                <div className="mt-1.5 font-mono text-xl font-bold tabular-nums text-[#171717] dark:text-white">
                  {formatCAD(simulatedSummary.cost90, true)}
                </div>
                <p
                  className={`mt-1 text-xs font-mono tabular-nums font-medium ${
                    costDelta90 < -500
                      ? 'text-emerald-600 dark:text-emerald-400'
                      : 'text-neutral-500 dark:text-neutral-400'
                  }`}
                >
                  {costDelta90 <= 0 ? '' : '+'}
                  {formatCAD(costDelta90)} net diff
                </p>
              </div>

              <div className="p-4 rounded-xl bg-[#F8F9FC] dark:bg-[#202024] border border-neutral-200 dark:border-neutral-800">
                <div className="flex items-center justify-between">
                  <span className="text-xs text-neutral-500 dark:text-neutral-400">
                    Retained Staff Impact
                  </span>
                  <TrendingDown className="w-4 h-4 text-emerald-500" />
                </div>
                <p className="mt-1.5 font-mono text-xl font-bold tabular-nums text-emerald-600 dark:text-emerald-400">
                  {(-departuresDelta90).toFixed(1)} saved
                </p>
                <p className="mt-1 text-xs text-neutral-500 dark:text-neutral-400">
                  {baselineSummary.expected90 > 0
                    ? `${((-departuresDelta90 / baselineSummary.expected90) * 100).toFixed(1)}% relative reduction`
                    : 'Baseline 0'}
                </p>
              </div>
            </div>

            <div className="h-72 rounded-xl border border-neutral-200 dark:border-neutral-800 p-3">
              <PlotlyChart
                isDark={isDark}
                className="h-full"
                data={[
                  {
                    type: 'bar',
                    name: 'Baseline Expected Exits (90d)',
                    x: departmentForecasts.map((d) => d.dept),
                    y: departmentForecasts.map((d) => Number(d.base90.toFixed(2))),
                    marker: { color: CHART_COLORS.orange },
                  },
                  {
                    type: 'bar',
                    name: 'Simulated Scenario Exits (90d)',
                    x: departmentForecasts.map((d) => d.dept),
                    y: departmentForecasts.map((d) => Number(d.sim90.toFixed(2))),
                    marker: { color: CHART_COLORS.emerald },
                  },
                ]}
                layout={{
                  barmode: 'group',
                  margin: { t: 18, r: 16, b: 64, l: 44 },
                  legend: { orientation: 'h', y: 1.15, x: 0 },
                  xaxis: { tickangle: -25 },
                  yaxis: { title: { text: 'Expected Departures' } },
                }}
              />
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
