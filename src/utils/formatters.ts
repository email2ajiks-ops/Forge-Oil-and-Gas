import { DashboardFilters, EmployeeRecord } from '../types/workforce';

export function formatCAD(amount: number, compact = false): string {
  if (!Number.isFinite(amount)) return '$0 CAD';
  if (compact && Math.abs(amount) >= 1_000_000) {
    return `$${(amount / 1_000_000).toFixed(2)}M CAD`;
  }
  if (compact && Math.abs(amount) >= 1_000) {
    return `$${(amount / 1_000).toFixed(0)}K CAD`;
  }
  return `${new Intl.NumberFormat('en-CA', {
    style: 'currency',
    currency: 'CAD',
    maximumFractionDigits: 0,
  }).format(amount)} CAD`;
}

export function formatPercent(ratio: number, decimals = 1): string {
  if (!Number.isFinite(ratio)) return '0.0%';
  return `${(ratio * 100).toFixed(decimals)}%`;
}

export function mean(values: Array<number | null>): number {
  const valid = values.filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  if (valid.length === 0) return 0;
  return valid.reduce((a, b) => a + b, 0) / valid.length;
}

export function pearsonCorrelation(xs: number[], ys: number[]): number {
  if (xs.length !== ys.length || xs.length < 3) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < xs.length; i++) {
    const a = xs[i] - mx;
    const b = ys[i] - my;
    num += a * b;
    dx += a * a;
    dy += b * b;
  }
  const denom = Math.sqrt(dx * dy);
  return denom > 1e-10 ? num / denom : 0;
}

export function applyWorkforceFilters(
  records: EmployeeRecord[],
  filters: DashboardFilters,
): EmployeeRecord[] {
  return records.filter((r) => {
    if (filters.department !== 'All' && r.Department !== filters.department) return false;
    if (filters.jobRole !== 'All' && r.Job_Role !== filters.jobRole) return false;
    if (filters.workLocation !== 'All' && r.Work_Location !== filters.workLocation) return false;
    if (filters.shiftPattern !== 'All' && r.Shift_Pattern !== filters.shiftPattern) return false;
    return true;
  });
}

export function getUniqueOptions(records: EmployeeRecord[], field: keyof EmployeeRecord): string[] {
  const set = new Set<string>();
  for (const r of records) {
    const val = String(r[field] ?? '').trim();
    if (val) set.add(val);
  }
  return Array.from(set).sort();
}
