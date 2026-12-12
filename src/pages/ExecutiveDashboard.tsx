import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  BrainCircuit,
  DollarSign,
  FilterX,
  RefreshCw,
  ShieldAlert,
  TrendingUp,
  UserCheck,
  UserMinus,
  Users,
  Clock,
  Smile,
} from 'lucide-react';
import { CHART_COLORS, PlotlyChart } from '../components/PlotlyChart';
import { AttritionModelBundle, predictWorkforce, summarizeWorkforcePredictions } from '../ml/attritionEngine';
import {
  AIExecutiveSummary,
  DashboardFilters,
  EmployeeRecord,
  WorkforceDataset,
} from '../types/workforce';
import {
  applyWorkforceFilters,
  formatCAD,
  formatPercent,
  getUniqueOptions,
  mean,
  pearsonCorrelation,
} from '../utils/formatters';

interface ExecutiveDashboardProps {
  dataset: WorkforceDataset;
  modelBundle: AttritionModelBundle;
  isDark: boolean;
}

export const ExecutiveDashboard: React.FC<ExecutiveDashboardProps> = ({
  dataset,
  modelBundle,
  isDark,
}) => {
  const [filters, setFilters] = useState<DashboardFilters>({
    department: 'All',
    jobRole: 'All',
    workLocation: 'All',
    shiftPattern: 'All',
  });

  const [aiSummary, setAiSummary] = useState<AIExecutiveSummary | null>(null);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);

  const departments = useMemo(
    () => getUniqueOptions(dataset.all, 'Department'),
    [dataset.all],
  );
  const jobRoles = useMemo(() => {
    const base =
      filters.department === 'All'
        ? dataset.all
        : dataset.all.filter((r) => r.Department === filters.department);
    return getUniqueOptions(base, 'Job_Role');
  }, [dataset.all, filters.department]);
  const workLocations = useMemo(
    () => getUniqueOptions(dataset.all, 'Work_Location'),
    [dataset.all],
  );
  const shiftPatterns = useMemo(
    () => getUniqueOptions(dataset.all, 'Shift_Pattern'),
    [dataset.all],
  );

  // Strictly separate cohorts while applying active filters
  const filteredCurrent = useMemo(
    () => applyWorkforceFilters(dataset.current, filters),
    [dataset.current, filters],
  );
  const filteredHistorical = useMemo(
    () => applyWorkforceFilters(dataset.eligibleHistorical90, filters),
    [dataset.eligibleHistorical90, filters],
  );
  const filteredRecentExits = useMemo(
    () => applyWorkforceFilters(dataset.recentExits, filters),
    [dataset.recentExits, filters],
  );

  // Model predictions on filtered current employees
  const currentPredictions = useMemo(
    () => predictWorkforce(filteredCurrent, modelBundle),
    [filteredCurrent, modelBundle],
  );
  const forecastSummary = useMemo(
    () => summarizeWorkforcePredictions(currentPredictions),
    [currentPredictions],
  );

  // Historical KPI stats
  const historicalAttritionRate = useMemo(() => {
    if (filteredHistorical.length === 0) return 0;
    const exits = filteredHistorical.filter((r) => r.Attrition_Within_90_Days === 1).length;
    return exits / filteredHistorical.length;
  }, [filteredHistorical]);

  const historicalExitCount = useMemo(
    () => filteredHistorical.filter((r) => r.Attrition_Within_90_Days === 1).length,
    [filteredHistorical],
  );

  const avgSatisfaction = useMemo(
    () => mean(filteredCurrent.map((r) => r.Job_Satisfaction_Score)),
    [filteredCurrent],
  );

  const avgOvertime = useMemo(
    () => mean(filteredCurrent.map((r) => r.Overtime_Hours_Last_30_Days)),
    [filteredCurrent],
  );

  // 1. Historical Attrition Trends by Snapshot Cohort
  const trendChartData = useMemo(() => {
    const byDate = new Map<string, { total: number; exits: number }>();
    for (const r of filteredHistorical) {
      const entry = byDate.get(r.Snapshot_Date) ?? { total: 0, exits: 0 };
      entry.total += 1;
      if (r.Attrition_Within_90_Days === 1) entry.exits += 1;
      byDate.set(r.Snapshot_Date, entry);
    }
    const dates = Array.from(byDate.keys()).sort();
    const rates = dates.map((d) => {
      const e = byDate.get(d)!;
      return Number(((e.exits / Math.max(1, e.total)) * 100).toFixed(1));
    });
    const counts = dates.map((d) => byDate.get(d)!.total);
    return { dates, rates, counts };
  }, [filteredHistorical]);

  // 2. Attrition Rate by Department
  const deptAttritionData = useMemo(() => {
    const map = new Map<string, { total: number; exits: number }>();
    for (const r of filteredHistorical) {
      const entry = map.get(r.Department) ?? { total: 0, exits: 0 };
      entry.total += 1;
      if (r.Attrition_Within_90_Days === 1) entry.exits += 1;
      map.set(r.Department, entry);
    }
    const items = Array.from(map.entries())
      .map(([dept, stats]) => ({
        dept,
        rate: (stats.exits / Math.max(1, stats.total)) * 100,
        exits: stats.exits,
        total: stats.total,
      }))
      .sort((a, b) => a.rate - b.rate);
    return items;
  }, [filteredHistorical]);

  // 3. Job Satisfaction vs Historical Attrition
  const satisfactionAttritionData = useMemo(() => {
    const scores = [1, 2, 3, 4, 5];
    return scores.map((score) => {
      const cohort = filteredHistorical.filter((r) => r.Job_Satisfaction_Score === score);
      const exits = cohort.filter((r) => r.Attrition_Within_90_Days === 1).length;
      const rate = cohort.length > 0 ? (exits / cohort.length) * 100 : 0;
      return {
        label: `${score} / 5`,
        rate: Number(rate.toFixed(1)),
        total: cohort.length,
        exits,
      };
    });
  }, [filteredHistorical]);

  // 4. Overtime and Workload Analysis
  const overtimeWorkloadData = useMemo(() => {
    const otBins = [
      { label: '0–9 hrs/mo', min: 0, max: 9 },
      { label: '10–19 hrs/mo', min: 10, max: 19 },
      { label: '20–30 hrs/mo', min: 20, max: 999 },
    ];
    const wlLevels = [
      { label: 'Low Workload (1–2)', min: 1, max: 2, color: CHART_COLORS.emerald },
      { label: 'Moderate Workload (3)', min: 3, max: 3, color: CHART_COLORS.amber },
      { label: 'High Workload (4–5)', min: 4, max: 5, color: CHART_COLORS.orange },
    ];
    return wlLevels.map((wl) => ({
      name: wl.label,
      color: wl.color,
      x: otBins.map((b) => b.label),
      y: otBins.map((b) => {
        const sub = filteredHistorical.filter(
          (r) =>
            r.Overtime_Hours_Last_30_Days !== null &&
            r.Overtime_Hours_Last_30_Days >= b.min &&
            r.Overtime_Hours_Last_30_Days <= b.max &&
            r.Workload_Score !== null &&
            r.Workload_Score >= wl.min &&
            r.Workload_Score <= wl.max,
        );
        if (sub.length === 0) return 0;
        const exits = sub.filter((r) => r.Attrition_Within_90_Days === 1).length;
        return Number(((exits / sub.length) * 100).toFixed(1));
      }),
      counts: otBins.map((b) => {
        return filteredHistorical.filter(
          (r) =>
            r.Overtime_Hours_Last_30_Days !== null &&
            r.Overtime_Hours_Last_30_Days >= b.min &&
            r.Overtime_Hours_Last_30_Days <= b.max &&
            r.Workload_Score !== null &&
            r.Workload_Score >= wl.min &&
            r.Workload_Score <= wl.max,
        ).length;
      }),
    }));
  }, [filteredHistorical]);

  // 5. Employee Retention & Risk Factors (Correlation with Attrition_Within_90_Days)
  const retentionFactorsData = useMemo(() => {
    const vars: Array<{ key: keyof EmployeeRecord; label: string }> = [
      { key: 'Job_Satisfaction_Score', label: 'Job Satisfaction' },
      { key: 'Engagement_Score', label: 'Engagement Score' },
      { key: 'Manager_Support_Score', label: 'Manager Support' },
      { key: 'Training_Hours_Last_90_Days', label: 'Training Hours (90d)' },
      { key: 'Work_Life_Balance_Score', label: 'Work-Life Balance' },
      { key: 'Tenure_Months', label: 'Tenure (Months)' },
      { key: 'Absence_Days_Last_90_Days', label: 'Absence Days (90d)' },
      { key: 'Months_Since_Last_Promotion', label: 'Promotion Gap (Mo)' },
      { key: 'Workload_Score', label: 'Workload Score' },
      { key: 'Overtime_Hours_Last_30_Days', label: 'Monthly Overtime' },
    ];

    return vars
      .map((v) => {
        const pairs = filteredHistorical
          .map((r) => ({
            x: r[v.key] as number | null,
            y: r.Attrition_Within_90_Days,
          }))
          .filter(
            (p): p is { x: number; y: number } =>
              typeof p.x === 'number' &&
              Number.isFinite(p.x) &&
              typeof p.y === 'number' &&
              Number.isFinite(p.y),
          );
        const corr = pearsonCorrelation(
          pairs.map((p) => p.x),
          pairs.map((p) => p.y),
        );
        return {
          label: v.label,
          corr: Number(corr.toFixed(3)),
        };
      })
      .sort((a, b) => a.corr - b.corr);
  }, [filteredHistorical]);

  // 6. Current Departmental Workforce Distribution by Location
  const workforceDistData = useMemo(() => {
    const depts = getUniqueOptions(filteredCurrent, 'Department');
    const locs = getUniqueOptions(filteredCurrent, 'Work_Location');
    const locColors = [CHART_COLORS.orange, CHART_COLORS.cyan, CHART_COLORS.purple, CHART_COLORS.emerald];
    return locs.map((loc, idx) => ({
      name: loc,
      x: depts,
      y: depts.map(
        (d) => filteredCurrent.filter((r) => r.Department === d && r.Work_Location === loc).length,
      ),
      color: locColors[idx % locColors.length],
    }));
  }, [filteredCurrent]);

  // 7. Correlation Heatmap
  const correlationMatrix = useMemo(() => {
    const cols: Array<{ key: keyof EmployeeRecord; label: string }> = [
      { key: 'Attrition_Within_90_Days', label: 'Attrition (90d)' },
      { key: 'Job_Satisfaction_Score', label: 'Satisfaction' },
      { key: 'Engagement_Score', label: 'Engagement' },
      { key: 'Overtime_Hours_Last_30_Days', label: 'Overtime' },
      { key: 'Workload_Score', label: 'Workload' },
      { key: 'Manager_Support_Score', label: 'Mgr Support' },
      { key: 'Work_Life_Balance_Score', label: 'Work-Life' },
      { key: 'Months_Since_Last_Promotion', label: 'Promo Gap' },
      { key: 'Training_Hours_Last_90_Days', label: 'Training' },
    ];
    const labels = cols.map((c) => c.label);
    const z: number[][] = cols.map((rowCol) =>
      cols.map((colCol) => {
        const xs: number[] = [];
        const ys: number[] = [];
        for (const r of filteredHistorical) {
          const a = r[rowCol.key];
          const b = r[colCol.key];
          if (typeof a === 'number' && typeof b === 'number' && Number.isFinite(a) && Number.isFinite(b)) {
            xs.push(a);
            ys.push(b);
          }
        }
        return Number(pearsonCorrelation(xs, ys).toFixed(2));
      }),
    );
    return { labels, z };
  }, [filteredHistorical]);

  const fetchExecutiveSummary = useCallback(async () => {
    setAiLoading(true);
    setAiError(null);
    try {
      const deptStats = deptAttritionData.map((d) => ({
        department: d.dept,
        historicalAttritionRatePct: Number(d.rate.toFixed(1)),
        historicalSampleSize: d.total,
        currentActiveHeadcount: filteredCurrent.filter((r) => r.Department === d.dept).length,
      }));

      const res = await fetch('/api/ai/executive-summary', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          filters,
          metrics: {
            activeEmployees: filteredCurrent.length,
            recentResignationsNov2026: filteredRecentExits.length,
            eligibleHistoricalCount: filteredHistorical.length,
            historical90DayAttritionRatePct: Number((historicalAttritionRate * 100).toFixed(1)),
            averageJobSatisfactionOutOf5: Number(avgSatisfaction.toFixed(2)),
            averageMonthlyOvertimeHours: Number(avgOvertime.toFixed(1)),
            expected90DayDepartures: Number(forecastSummary.expected90.toFixed(1)),
            expected90DayDepartures95CI: forecastSummary.ci90.map((v) => Number(v.toFixed(1))),
            expected90DayReplacementCostCAD: Math.round(forecastSummary.cost90),
          },
          departmentStats: deptStats,
          topDrivers: modelBundle.featureWeights90.slice(0, 6).map((f) => ({
            factor: f.displayName,
            standardizedLogOddsWeight: Number(f.coefficient.toFixed(3)),
            direction: f.direction,
          })),
          recentExits: filteredRecentExits.map((r) => ({
            id: r.Employee_ID,
            department: r.Department,
            role: r.Job_Role,
            location: r.Work_Location,
            exitDate: r.Exit_Date,
            satisfaction: r.Job_Satisfaction_Score,
            managerSupport: r.Manager_Support_Score,
            engagement: r.Engagement_Score,
          })),
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Failed to generate AI executive summary.');
      }
      setAiSummary(data);
    } catch (err) {
      setAiError(err instanceof Error ? err.message : 'Unable to reach AI executive briefing service.');
    } finally {
      setAiLoading(false);
    }
  }, [
    avgOvertime,
    avgSatisfaction,
    deptAttritionData,
    filteredCurrent,
    filteredHistorical.length,
    filteredRecentExits,
    filters,
    forecastSummary,
    historicalAttritionRate,
    modelBundle.featureWeights90,
  ]);

  useEffect(() => {
    fetchExecutiveSummary();
    // Only auto-run once when dataset/model first mounts; user can click Refresh for updated filter briefings
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dataset.sourceLabel]);

  const hasActiveFilters =
    filters.department !== 'All' ||
    filters.jobRole !== 'All' ||
    filters.workLocation !== 'All' ||
    filters.shiftPattern !== 'All';

  const resetFilters = () => {
    setFilters({
      department: 'All',
      jobRole: 'All',
      workLocation: 'All',
      shiftPattern: 'All',
    });
  };

  return (
    <div className="space-y-6">
      {/* Scope & Filters Bar */}
      <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-4 sm:p-5">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-[#171717] dark:text-white">
              Workforce Scope & Cohort Filters
            </h2>
            <p className="mt-0.5 text-xs text-neutral-500 dark:text-neutral-400">
              Snapshot reference: 1 December 2026 · Synthetic demonstration dataset · Historical, Current, and Recent Exit cohorts separated
            </p>
          </div>
          {hasActiveFilters && (
            <button
              type="button"
              onClick={resetFilters}
              className="inline-flex items-center gap-1.5 self-start lg:self-auto px-3 py-1.5 text-xs font-medium rounded-lg border border-neutral-200 dark:border-neutral-700 text-neutral-700 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <FilterX className="w-3.5 h-3.5" />
              Reset Filters
            </button>
          )}
        </div>

        <div className="mt-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          <div>
            <label className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1">
              Department
            </label>
            <select
              value={filters.department}
              onChange={(e) =>
                setFilters((f) => ({ ...f, department: e.target.value, jobRole: 'All' }))
              }
              className="w-full h-10 px-3 text-sm rounded-lg border border-neutral-200 dark:border-neutral-700 bg-[#F8F9FC] dark:bg-[#222226] text-[#171717] dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
            >
              <option value="All">All Departments ({departments.length})</option>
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
              value={filters.jobRole}
              onChange={(e) => setFilters((f) => ({ ...f, jobRole: e.target.value }))}
              className="w-full h-10 px-3 text-sm rounded-lg border border-neutral-200 dark:border-neutral-700 bg-[#F8F9FC] dark:bg-[#222226] text-[#171717] dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
            >
              <option value="All">All Roles ({jobRoles.length})</option>
              {jobRoles.map((r) => (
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
              value={filters.workLocation}
              onChange={(e) => setFilters((f) => ({ ...f, workLocation: e.target.value }))}
              className="w-full h-10 px-3 text-sm rounded-lg border border-neutral-200 dark:border-neutral-700 bg-[#F8F9FC] dark:bg-[#222226] text-[#171717] dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
            >
              <option value="All">All Locations ({workLocations.length})</option>
              {workLocations.map((l) => (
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
              value={filters.shiftPattern}
              onChange={(e) => setFilters((f) => ({ ...f, shiftPattern: e.target.value }))}
              className="w-full h-10 px-3 text-sm rounded-lg border border-neutral-200 dark:border-neutral-700 bg-[#F8F9FC] dark:bg-[#222226] text-[#171717] dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
            >
              <option value="All">All Shifts ({shiftPatterns.length})</option>
              {shiftPatterns.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>
        </div>
      </section>

      {/* 7 KPI Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
              Total Active Employees
            </span>
            <Users className="w-4 h-4 text-[#FF6B00]" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold tabular-nums text-[#171717] dark:text-white">
            {filteredCurrent.length}
          </p>
          <p className="mt-1 text-xs text-neutral-500 dark:text-neutral-400">
            Current cohort · As of 1 Dec 2026
          </p>
        </div>

        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
              Recent Employee Resignations
            </span>
            <UserMinus className="w-4 h-4 text-red-500" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold tabular-nums text-[#171717] dark:text-white">
            {filteredRecentExits.length}
          </p>
          <p className="mt-1 text-xs text-neutral-500 dark:text-neutral-400">
            Voluntary exits · Nov 2026 reporting window
          </p>
        </div>

        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
              Historical 90-Day Attrition
            </span>
            <TrendingUp className="w-4 h-4 text-[#FF8C42]" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold tabular-nums text-[#171717] dark:text-white">
            {formatPercent(historicalAttritionRate)}
          </p>
          <p className="mt-1 text-xs tabular-nums text-neutral-500 dark:text-neutral-400">
            {historicalExitCount} exits across {filteredHistorical.length} eligible records
          </p>
        </div>

        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
              Avg Employee Satisfaction
            </span>
            <Smile className="w-4 h-4 text-emerald-500" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold tabular-nums text-[#171717] dark:text-white">
            {filteredCurrent.length > 0 ? `${avgSatisfaction.toFixed(2)} / 5.0` : '—'}
          </p>
          <p className="mt-1 text-xs text-neutral-500 dark:text-neutral-400">
            Active workforce mean score
          </p>
        </div>

        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
              Avg Monthly Overtime
            </span>
            <Clock className="w-4 h-4 text-cyan-500" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold tabular-nums text-[#171717] dark:text-white">
            {filteredCurrent.length > 0 ? `${avgOvertime.toFixed(1)} hrs` : '—'}
          </p>
          <p className="mt-1 text-xs text-neutral-500 dark:text-neutral-400">
            Last 30 days per active employee
          </p>
        </div>

        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
              Expected Departures (90d)
            </span>
            <ShieldAlert className="w-4 h-4 text-[#FF6B00]" />
          </div>
          <p className="mt-2 font-mono text-2xl font-bold tabular-nums text-[#FF6B00] dark:text-[#FF8C42]">
            {forecastSummary.expected90.toFixed(1)}
          </p>
          <p className="mt-1 text-xs font-mono tabular-nums text-neutral-500 dark:text-neutral-400">
            95% CI: {forecastSummary.ci90[0].toFixed(1)} – {forecastSummary.ci90[1].toFixed(1)} staff
          </p>
        </div>

        <div className="sm:col-span-2 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
              Estimated 90-Day Replacement Cost Exposure
            </span>
            <DollarSign className="w-4 h-4 text-[#FF6B00]" />
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-x-4 gap-y-1">
            <p className="font-mono text-2xl font-bold tabular-nums text-[#171717] dark:text-white">
              {formatCAD(forecastSummary.cost90)}
            </p>
            <span className="text-xs font-mono tabular-nums text-neutral-500 dark:text-neutral-400">
              95% CI: {formatCAD(forecastSummary.costCi90[0], true)} –{' '}
              {formatCAD(forecastSummary.costCi90[1], true)}
            </span>
          </div>
          <p className="mt-1 text-xs text-neutral-500 dark:text-neutral-400">
            Sum of model-predicted 90-day resignation probabilities multiplied by role replacement cost (CAD)
          </p>
        </div>
      </section>

      {/* AI Executive Summary Panel */}
      <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5 sm:p-6">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3 pb-4 border-b border-neutral-200 dark:border-neutral-800">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-lg bg-[#FFF0E5] dark:bg-[#FF6B00]/15 flex items-center justify-center text-[#FF6B00]">
              <BrainCircuit className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-base font-semibold text-[#171717] dark:text-white">
                AI Executive Workforce Briefing
              </h3>
              <p className="text-xs text-neutral-500 dark:text-neutral-400">
                Synthesized from active filter scope · Distinguishes observed association from causation
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={fetchExecutiveSummary}
            disabled={aiLoading}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold rounded-lg bg-[#FF6B00] text-white hover:bg-[#E55F00] disabled:opacity-60 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${aiLoading ? 'animate-spin' : ''}`} />
            {aiLoading ? 'Generating Briefing...' : 'Refresh AI Briefing'}
          </button>
        </div>

        {aiError && (
          <div className="mt-4 flex items-start gap-2.5 p-3.5 rounded-lg border border-red-200 dark:border-red-900/50 bg-red-50 dark:bg-red-950/30 text-sm text-red-700 dark:text-red-300">
            <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
            <div>
              <p className="font-medium">Executive summary unavailable</p>
              <p className="text-xs mt-0.5 opacity-90">{aiError}</p>
            </div>
          </div>
        )}

        {aiLoading && !aiSummary && (
          <div className="mt-4 space-y-3 animate-pulse">
            <div className="h-4 bg-neutral-200 dark:bg-neutral-800 rounded w-3/4" />
            <div className="h-4 bg-neutral-200 dark:bg-neutral-800 rounded w-full" />
            <div className="h-4 bg-neutral-200 dark:bg-neutral-800 rounded w-5/6" />
          </div>
        )}

        {aiSummary && (
          <div className="mt-4 space-y-5">
            <p className="text-sm leading-relaxed text-neutral-800 dark:text-neutral-200">
              {aiSummary.executiveOverview}
            </p>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div>
                <h4 className="text-xs font-semibold tracking-wide text-neutral-500 dark:text-neutral-400 mb-2.5">
                  Key Observed Findings
                </h4>
                <ul className="space-y-2">
                  {aiSummary.keyFindings.map((finding, idx) => (
                    <li
                      key={idx}
                      className="flex items-start gap-2 text-sm text-neutral-700 dark:text-neutral-300"
                    >
                      <span className="mt-1.5 w-1.5 h-1.5 rounded-full bg-[#FF6B00] shrink-0" />
                      <span>{finding}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div>
                <h4 className="text-xs font-semibold tracking-wide text-neutral-500 dark:text-neutral-400 mb-2.5">
                  Supportive Retention Recommendations
                </h4>
                <div className="space-y-2.5">
                  {aiSummary.supportiveRecommendations.map((rec, idx) => (
                    <div
                      key={idx}
                      className="p-3 rounded-lg bg-[#F8F9FC] dark:bg-[#202024] border border-neutral-200/80 dark:border-neutral-800"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-[#171717] dark:text-white">
                          {rec.title}
                        </span>
                        <span className="text-[11px] font-medium text-[#FF6B00] dark:text-[#FF8C42] shrink-0">
                          {rec.targetGroup}
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-neutral-600 dark:text-neutral-400">
                        {rec.rationale}
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="pt-3 border-t border-neutral-200 dark:border-neutral-800 flex items-start gap-2 text-xs text-neutral-600 dark:text-neutral-400">
              <UserCheck className="w-4 h-4 text-emerald-600 dark:text-emerald-400 shrink-0 mt-0.5" />
              <span>
                <strong className="font-semibold text-[#171717] dark:text-neutral-200">
                  Association vs. Causation:
                </strong>{' '}
                {aiSummary.causationCaveat}
              </span>
            </div>
          </div>
        )}
      </section>

      {/* Recent Resignations Context Table */}
      <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 mb-3">
          <div>
            <h3 className="text-base font-semibold text-[#171717] dark:text-white">
              Recent Resignations (November 2026 Cohort)
            </h3>
            <p className="text-xs text-neutral-500 dark:text-neutral-400">
              Separated from Active and Historical training cohorts to prevent target leakage
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-neutral-500 dark:text-neutral-400">
            {filteredRecentExits.length} record(s) matching filters
          </span>
        </div>

        {filteredRecentExits.length === 0 ? (
          <p className="text-sm text-neutral-500 dark:text-neutral-400 py-4">
            No recent exit records match the active filter criteria.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-sm">
              <thead>
                <tr className="border-b border-neutral-200 dark:border-neutral-800 text-xs text-neutral-500 dark:text-neutral-400">
                  <th className="py-2.5 pr-4 font-medium">Employee ID</th>
                  <th className="py-2.5 pr-4 font-medium">Department</th>
                  <th className="py-2.5 pr-4 font-medium">Job Role</th>
                  <th className="py-2.5 pr-4 font-medium">Location</th>
                  <th className="py-2.5 pr-4 font-medium">Exit Date</th>
                  <th className="py-2.5 pr-4 font-medium text-right">Satisfaction</th>
                  <th className="py-2.5 pr-4 font-medium text-right">Mgr Support</th>
                  <th className="py-2.5 font-medium text-right">Replacement Cost</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-100 dark:divide-neutral-800/70">
                {filteredRecentExits.map((ex) => (
                  <tr key={ex.Employee_ID} className="hover:bg-neutral-50 dark:hover:bg-neutral-800/40">
                    <td className="py-2.5 pr-4 font-mono text-xs font-semibold text-[#FF6B00]">
                      {ex.Employee_ID}
                    </td>
                    <td className="py-2.5 pr-4 text-[#171717] dark:text-neutral-200">
                      {ex.Department}
                    </td>
                    <td className="py-2.5 pr-4 text-neutral-600 dark:text-neutral-300">
                      {ex.Job_Role}
                    </td>
                    <td className="py-2.5 pr-4 text-neutral-600 dark:text-neutral-300">
                      {ex.Work_Location}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-neutral-600 dark:text-neutral-300">
                      {ex.Exit_Date}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-right">
                      {ex.Job_Satisfaction_Score ?? '—'} / 5
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-xs tabular-nums text-right">
                      {ex.Manager_Support_Score ?? '—'} / 5
                    </td>
                    <td className="py-2.5 font-mono text-xs tabular-nums text-right text-[#171717] dark:text-neutral-200">
                      {formatCAD(ex.Estimated_Replacement_Cost_CAD ?? 0)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Interactive Visualizations Grid */}
      {filteredHistorical.length === 0 ? (
        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-8 text-center">
          <p className="text-sm font-medium text-[#171717] dark:text-white">
            No eligible historical records match the selected filters.
          </p>
          <p className="mt-1 text-xs text-neutral-500 dark:text-neutral-400">
            Adjust or reset the filter bar above to view historical attrition patterns.
          </p>
        </div>
      ) : (
        <section className="grid grid-cols-1 xl:grid-cols-2 gap-6">
          {/* Chart 1: Historical Attrition Trends */}
          <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
            <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
              Historical Snapshot Cohort 90-Day Attrition Trends
            </h3>
            <p className="mt-0.5 text-xs text-neutral-500 dark:text-neutral-400">
              Snapshot cohort attrition rate (%) and sample size (not monthly headcounts)
            </p>
            <div className="mt-2 h-72">
              <PlotlyChart
                isDark={isDark}
                className="h-full"
                data={[
                  {
                    x: trendChartData.dates,
                    y: trendChartData.counts,
                    type: 'bar',
                    name: 'Snapshot Cohort Size',
                    yaxis: 'y2',
                    marker: { color: isDark ? 'rgba(6,182,212,0.28)' : 'rgba(6,182,212,0.25)' },
                  },
                  {
                    x: trendChartData.dates,
                    y: trendChartData.rates,
                    type: 'scatter',
                    mode: 'lines+markers',
                    name: '90-Day Attrition Rate (%)',
                    line: { color: CHART_COLORS.orange, width: 2.5 },
                    marker: { color: CHART_COLORS.orange, size: 6 },
                  },
                ]}
                layout={{
                  margin: { t: 18, r: 46, b: 44, l: 48 },
                  legend: { orientation: 'h', y: 1.12, x: 0 },
                  yaxis: { title: { text: 'Attrition Rate (%)' }, range: [0, 75] },
                  yaxis2: {
                    title: { text: 'Snapshot Sample n' },
                    overlaying: 'y',
                    side: 'right',
                    showgrid: false,
                  },
                }}
              />
            </div>
          </div>

          {/* Chart 2: Attrition Rate by Department */}
          <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
            <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
              Historical 90-Day Attrition Rate by Department
            </h3>
            <p className="mt-0.5 text-xs text-neutral-500 dark:text-neutral-400">
              Percentage of eligible historical snapshots resulting in resignation within 90 days
            </p>
            <div className="mt-2 h-72">
              <PlotlyChart
                isDark={isDark}
                className="h-full"
                data={[
                  {
                    type: 'bar',
                    orientation: 'h',
                    y: deptAttritionData.map((d) => d.dept),
                    x: deptAttritionData.map((d) => Number(d.rate.toFixed(1))),
                    text: deptAttritionData.map((d) => `${d.rate.toFixed(1)}% (${d.exits}/${d.total})`),
                    textposition: 'outside',
                    cliponaxis: false,
                    marker: {
                      color: deptAttritionData.map((d) =>
                        d.rate >= 34
                          ? CHART_COLORS.orange
                          : d.rate >= 28
                          ? CHART_COLORS.orangeVibrant
                          : CHART_COLORS.cyan,
                      ),
                    },
                  },
                ]}
                layout={{
                  margin: { t: 12, r: 72, b: 42, l: 125 },
                  xaxis: { title: { text: '90-Day Attrition Rate (%)' }, range: [0, 55] },
                  yaxis: { automargin: true },
                }}
              />
            </div>
          </div>

          {/* Chart 3: Job Satisfaction vs Historical Attrition */}
          <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
            <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
              Job Satisfaction vs. Historical Attrition Rate
            </h3>
            <p className="mt-0.5 text-xs text-neutral-500 dark:text-neutral-400">
              Observed attrition drops sharply as satisfaction improves from 1/5 to 5/5
            </p>
            <div className="mt-2 h-72">
              <PlotlyChart
                isDark={isDark}
                className="h-full"
                data={[
                  {
                    type: 'bar',
                    x: satisfactionAttritionData.map((s) => s.label),
                    y: satisfactionAttritionData.map((s) => s.rate),
                    text: satisfactionAttritionData.map((s) => `${s.rate}% (n=${s.total})`),
                    textposition: 'outside',
                    marker: {
                      color: [
                        CHART_COLORS.rose,
                        CHART_COLORS.orange,
                        CHART_COLORS.amber,
                        CHART_COLORS.cyan,
                        CHART_COLORS.emerald,
                      ],
                    },
                  },
                ]}
                layout={{
                  margin: { t: 22, r: 20, b: 44, l: 48 },
                  xaxis: { title: { text: 'Job Satisfaction Score' } },
                  yaxis: { title: { text: '90-Day Attrition Rate (%)' }, range: [0, 65] },
                }}
              />
            </div>
          </div>

          {/* Chart 4: Overtime and Workload Analysis */}
          <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
            <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
              Overtime & Workload Interaction Analysis
            </h3>
            <p className="mt-0.5 text-xs text-neutral-500 dark:text-neutral-400">
              90-day historical attrition rate (%) segmented by monthly overtime and workload tier
            </p>
            <div className="mt-2 h-72">
              <PlotlyChart
                isDark={isDark}
                className="h-full"
                data={overtimeWorkloadData.map((trace) => ({
                  type: 'bar',
                  name: trace.name,
                  x: trace.x,
                  y: trace.y,
                  customdata: trace.counts,
                  hovertemplate: '%{x}<br>Attrition: %{y}%<br>Sample n=%{customdata}<extra></extra>',
                  marker: { color: trace.color },
                }))}
                layout={{
                  barmode: 'group',
                  margin: { t: 18, r: 20, b: 44, l: 48 },
                  legend: { orientation: 'h', y: 1.15, x: 0 },
                  xaxis: { title: { text: 'Monthly Overtime Bracket' } },
                  yaxis: { title: { text: '90-Day Attrition Rate (%)' }, range: [0, 60] },
                }}
              />
            </div>
          </div>

          {/* Chart 5: Employee Retention & Risk Factors */}
          <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
            <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
              Employee Retention vs. Attrition Factors
            </h3>
            <p className="mt-0.5 text-xs text-neutral-500 dark:text-neutral-400">
              Pearson correlation (r) with 90-day attrition (negative = protective; positive = risk association)
            </p>
            <div className="mt-2 h-72">
              <PlotlyChart
                isDark={isDark}
                className="h-full"
                data={[
                  {
                    type: 'bar',
                    orientation: 'h',
                    y: retentionFactorsData.map((d) => d.label),
                    x: retentionFactorsData.map((d) => d.corr),
                    text: retentionFactorsData.map((d) => (d.corr >= 0 ? `+${d.corr.toFixed(2)}` : d.corr.toFixed(2))),
                    textposition: 'outside',
                    cliponaxis: false,
                    marker: {
                      color: retentionFactorsData.map((d) =>
                        d.corr < 0 ? CHART_COLORS.emerald : CHART_COLORS.orange,
                      ),
                    },
                  },
                ]}
                layout={{
                  margin: { t: 12, r: 50, b: 42, l: 135 },
                  xaxis: { title: { text: 'Correlation (r)' }, range: [-0.45, 0.45], zeroline: true },
                  yaxis: { automargin: true },
                }}
              />
            </div>
          </div>

          {/* Chart 6: Departmental Workforce Distribution */}
          <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
            <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
              Current Active Workforce Distribution by Department & Location
            </h3>
            <p className="mt-0.5 text-xs text-neutral-500 dark:text-neutral-400">
              Active headcount as of 1 December 2026 across Alberta operating hubs
            </p>
            <div className="mt-2 h-72">
              <PlotlyChart
                isDark={isDark}
                className="h-full"
                data={workforceDistData.map((trace) => ({
                  type: 'bar',
                  name: trace.name,
                  x: trace.x,
                  y: trace.y,
                  marker: { color: trace.color },
                }))}
                layout={{
                  barmode: 'stack',
                  margin: { t: 18, r: 20, b: 68, l: 48 },
                  legend: { orientation: 'h', y: 1.15, x: 0 },
                  xaxis: { tickangle: -25 },
                  yaxis: { title: { text: 'Active Employees' } },
                }}
              />
            </div>
          </div>

          {/* Chart 7: Correlation Heat Map */}
          <div className="xl:col-span-2 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
            <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
              Workforce Variable & Historical Attrition Correlation Heat Map
            </h3>
            <p className="mt-0.5 text-xs text-neutral-500 dark:text-neutral-400">
              Pairwise Pearson correlations across eligible historical observations (association only, not causal proof)
            </p>
            <div className="mt-2 h-96">
              <PlotlyChart
                isDark={isDark}
                className="h-full"
                data={[
                  {
                    type: 'heatmap',
                    x: correlationMatrix.labels,
                    y: correlationMatrix.labels,
                    z: correlationMatrix.z,
                    zmin: -1,
                    zmax: 1,
                    colorscale: [
                      [0, '#06B6D4'],
                      [0.5, isDark ? '#26262A' : '#F8F9FC'],
                      [1, '#FF6B00'],
                    ],
                    text: correlationMatrix.z.map((row) =>
                      row.map((val) => val.toFixed(2)),
                    ) as unknown as string[],
                    texttemplate: '%{text}',
                    textfont: { size: 11 },
                    hovertemplate: '%{y} vs %{x}: r = %{z:.2f}<extra></extra>',
                  },
                ]}
                layout={{
                  margin: { t: 16, r: 24, b: 78, l: 105 },
                  xaxis: { tickangle: -25 },
                  yaxis: { autorange: 'reversed' },
                }}
              />
            </div>
          </div>
        </section>
      )}
    </div>
  );
};
