import Papa from 'papaparse';
import { EmployeeRecord, RecordType, WorkforceDataset } from '../types/workforce';

export const DEFAULT_CSV_PATH = '/assets/aistudio/Forge_Oil_and_Gas_Employee_Attrition_c10d79eb.csv';
export const SNAPSHOT_REFERENCE_DATE = '2026-12-01';

const REQUIRED_COLUMNS = [
  'Employee_ID',
  'Record_Type',
  'Snapshot_Date',
  'Department',
  'Job_Role',
  'Work_Location',
  'Shift_Pattern',
  'Annual_Salary_CAD',
  'Overtime_Hours_Last_30_Days',
  'Workload_Score',
  'Job_Satisfaction_Score',
  'Work_Life_Balance_Score',
  'Manager_Support_Score',
  'Engagement_Score',
  'Estimated_Replacement_Cost_CAD',
];

function parseNumber(val: unknown): number | null {
  if (val === null || val === undefined) return null;
  const s = String(val).trim();
  if (s === '' || s.toLowerCase() === 'null' || s.toLowerCase() === 'na' || s.toLowerCase() === 'nan') {
    return null;
  }
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function parseString(val: unknown, fallback = ''): string {
  if (val === null || val === undefined) return fallback;
  const s = String(val).trim();
  return s === '' ? fallback : s;
}

function daysBetween(startDateStr: string, endDateStr: string): number | null {
  if (!startDateStr || !endDateStr) return null;
  const s = new Date(`${startDateStr}T00:00:00Z`);
  const e = new Date(`${endDateStr}T00:00:00Z`);
  if (Number.isNaN(s.getTime()) || Number.isNaN(e.getTime())) return null;
  return Math.round((e.getTime() - s.getTime()) / (1000 * 60 * 60 * 24));
}

function normalizeRecordType(raw: string): RecordType | null {
  const cleaned = raw.trim().toLowerCase();
  if (cleaned === 'historical') return 'Historical';
  if (cleaned === 'current') return 'Current';
  if (cleaned === 'recent exit' || cleaned === 'recent_exit' || cleaned === 'recentexit') return 'Recent Exit';
  return null;
}

export function parseWorkforceCSV(csvText: string, sourceLabel: string): WorkforceDataset {
  const parsed = Papa.parse<Record<string, string>>(csvText, {
    header: true,
    skipEmptyLines: true,
    transformHeader: (h) => h.trim(),
  });

  if (parsed.errors && parsed.errors.length > 0 && parsed.data.length === 0) {
    throw new Error(`CSV parsing failed: ${parsed.errors[0].message}`);
  }

  const fields = parsed.meta.fields ?? [];
  const missingCols = REQUIRED_COLUMNS.filter((col) => !fields.includes(col));
  if (missingCols.length > 0) {
    throw new Error(`Uploaded CSV is missing required columns: ${missingCols.join(', ')}`);
  }

  if (parsed.data.length === 0) {
    throw new Error('The CSV file contains no data rows.');
  }

  const warnings: string[] = [];
  if (parsed.errors.length > 0) {
    warnings.push(`${parsed.errors.length} minor CSV row formatting warning(s) encountered.`);
  }

  const all: EmployeeRecord[] = [];
  let skippedRows = 0;

  for (const row of parsed.data) {
    const id = parseString(row.Employee_ID);
    const recType = normalizeRecordType(parseString(row.Record_Type));
    const snapDate = parseString(row.Snapshot_Date);
    if (!id || !recType || !snapDate) {
      skippedRows++;
      continue;
    }

    const exitDate = parseString(row.Exit_Date);
    const followUp = daysBetween(snapDate, SNAPSHOT_REFERENCE_DATE) ?? 0;
    const daysToExit = exitDate ? daysBetween(snapDate, exitDate) : null;

    const salary = parseNumber(row.Annual_Salary_CAD);
    const estCostRaw = parseNumber(row.Estimated_Replacement_Cost_CAD);
    const estCost = estCostRaw ?? (salary !== null ? Math.round(salary * 0.45) : null);

    all.push({
      Employee_ID: id,
      Record_Type: recType,
      Snapshot_Date: snapDate,
      Department: parseString(row.Department, 'Unknown'),
      Job_Role: parseString(row.Job_Role, 'Unknown'),
      Work_Location: parseString(row.Work_Location, 'Calgary'),
      Work_Arrangement: parseString(row.Work_Arrangement, 'Office'),
      Shift_Pattern: parseString(row.Shift_Pattern, 'Day'),
      Employment_Type: parseString(row.Employment_Type, 'Permanent'),
      Hire_Date: parseString(row.Hire_Date),
      Tenure_Months: parseNumber(row.Tenure_Months),
      Annual_Salary_CAD: salary,
      Overtime_Hours_Last_30_Days: parseNumber(row.Overtime_Hours_Last_30_Days),
      Workload_Score: parseNumber(row.Workload_Score),
      Job_Satisfaction_Score: parseNumber(row.Job_Satisfaction_Score),
      Work_Life_Balance_Score: parseNumber(row.Work_Life_Balance_Score),
      Manager_Support_Score: parseNumber(row.Manager_Support_Score),
      Engagement_Score: parseNumber(row.Engagement_Score),
      Performance_Rating: parseNumber(row.Performance_Rating),
      Training_Hours_Last_90_Days: parseNumber(row.Training_Hours_Last_90_Days),
      Absence_Days_Last_90_Days: parseNumber(row.Absence_Days_Last_90_Days),
      Months_Since_Last_Promotion: parseNumber(row.Months_Since_Last_Promotion),
      Estimated_Replacement_Cost_CAD: estCost,
      Attrition_Within_90_Days: parseNumber(row.Attrition_Within_90_Days),
      Exit_Date: exitDate,
      Employment_Status: parseString(row.Employment_Status),
      daysToExit,
      followUpDays: followUp,
    });
  }

  if (skippedRows > 0) {
    warnings.push(`Skipped ${skippedRows} incomplete row(s) missing Employee_ID, Record_Type, or Snapshot_Date.`);
  }

  const historical = all.filter((r) => r.Record_Type === 'Historical');
  const current = all.filter((r) => r.Record_Type === 'Current');
  const recentExits = all.filter((r) => r.Record_Type === 'Recent Exit');

  const eligibleHistorical90 = historical.filter(
    (r) =>
      r.followUpDays >= 90 &&
      (r.Attrition_Within_90_Days === 0 || r.Attrition_Within_90_Days === 1),
  );

  if (eligibleHistorical90.length < historical.length) {
    const excluded = historical.length - eligibleHistorical90.length;
    warnings.push(
      `Excluded ${excluded} historical record(s) with <90 days follow-up or missing Attrition_Within_90_Days outcome.`,
    );
  }

  if (current.length === 0) {
    warnings.push('No Current employee records found in dataset.');
  }

  return {
    all,
    historical,
    eligibleHistorical90,
    current,
    recentExits,
    referenceDate: SNAPSHOT_REFERENCE_DATE,
    sourceLabel,
    warnings,
  };
}

export async function loadDefaultWorkforceDataset(): Promise<WorkforceDataset> {
  const res = await fetch(DEFAULT_CSV_PATH);
  if (!res.ok) {
    throw new Error(`Failed to fetch default dataset (${res.status} ${res.statusText}).`);
  }
  const text = await res.text();
  return parseWorkforceCSV(text, 'Forge_Oil_and_Gas_Employee_Attrition.csv (Default)');
}
