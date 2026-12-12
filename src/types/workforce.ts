export type RecordType = 'Historical' | 'Current' | 'Recent Exit';

export interface EmployeeRecord {
  Employee_ID: string;
  Record_Type: RecordType;
  Snapshot_Date: string;
  Department: string;
  Job_Role: string;
  Work_Location: string;
  Work_Arrangement: string;
  Shift_Pattern: string;
  Employment_Type: string;
  Hire_Date: string;
  Tenure_Months: number | null;
  Annual_Salary_CAD: number | null;
  Overtime_Hours_Last_30_Days: number | null;
  Workload_Score: number | null;
  Job_Satisfaction_Score: number | null;
  Work_Life_Balance_Score: number | null;
  Manager_Support_Score: number | null;
  Engagement_Score: number | null;
  Performance_Rating: number | null;
  Training_Hours_Last_90_Days: number | null;
  Absence_Days_Last_90_Days: number | null;
  Months_Since_Last_Promotion: number | null;
  Estimated_Replacement_Cost_CAD: number | null;
  Attrition_Within_90_Days: number | null;
  Exit_Date: string;
  Employment_Status: string;
  daysToExit: number | null;
  followUpDays: number;
}

export interface WorkforceDataset {
  all: EmployeeRecord[];
  historical: EmployeeRecord[];
  eligibleHistorical90: EmployeeRecord[];
  current: EmployeeRecord[];
  recentExits: EmployeeRecord[];
  referenceDate: string;
  sourceLabel: string;
  warnings: string[];
}

export interface DashboardFilters {
  department: string;
  jobRole: string;
  workLocation: string;
  shiftPattern: string;
}

export interface HorizonMetrics {
  horizonDays: 30 | 60 | 90;
  supported: boolean;
  unsupportedReason?: string;
  trainCount: number;
  testCount: number;
  trainPositives: number;
  testPositives: number;
  trainDateRange: [string, string];
  testDateRange: [string, string];
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  rocAuc: number;
  confusionMatrix: { tp: number; fp: number; tn: number; fn: number };
}

export interface FeatureWeightInfo {
  featureName: string;
  displayName: string;
  coefficient: number;
  oddsRatio: number;
  direction: 'risk' | 'protective';
}

export interface EmployeePrediction {
  employeeId: string;
  department: string;
  jobRole: string;
  workLocation: string;
  replacementCostCAD: number;
  prob90: number;
  se90: number;
  prob60: number | null;
  se60: number | null;
  prob30: number | null;
  se30: number | null;
}

export interface WhatIfAdjustments {
  salaryIncreasePct: number; // 0 to 25
  overtimeReductionHours: number; // 0 to 20
  satisfactionBoost: number; // 0 to 2.0
  workloadReduction: number; // 0 to 2.0
  managerSupportBoost: number; // 0 to 2.0
}

export interface SimulatorProfileInput {
  Department: string;
  Job_Role: string;
  Work_Location: string;
  Shift_Pattern: string;
  Work_Arrangement: string;
  Employment_Type: string;
  Annual_Salary_CAD: number;
  Tenure_Months: number;
  Overtime_Hours_Last_30_Days: number;
  Workload_Score: number;
  Job_Satisfaction_Score: number;
  Work_Life_Balance_Score: number;
  Manager_Support_Score: number;
  Engagement_Score: number;
  Performance_Rating: number;
  Training_Hours_Last_90_Days: number;
  Months_Since_Last_Promotion: number;
  Absence_Days_Last_90_Days: number;
}

export interface LocalContribution {
  featureName: string;
  displayName: string;
  logOddsContribution: number;
  direction: 'increases_risk' | 'reduces_risk';
  userValueLabel: string;
}

export interface SingleProfilePredictionResult {
  prob30: number | null;
  prob60: number | null;
  prob90: number;
  ci90: [number, number];
  ci60: [number, number] | null;
  ci30: [number, number] | null;
  stayProb30: number | null;
  stayProb60: number | null;
  stayProb90: number;
  windowProbs: {
    days0to30: number;
    days31to60: number;
    days61to90: number;
    beyond90: number;
    mostLikelyWindow: string;
    monotonicityAdjusted: boolean;
  } | null;
  topDrivers: LocalContribution[];
  interventions: Array<{
    title: string;
    detail: string;
    priority: 'High' | 'Medium' | 'Preventive';
  }>;
}

export interface AIExecutiveSummary {
  executiveOverview: string;
  keyFindings: string[];
  causationCaveat: string;
  supportiveRecommendations: Array<{
    title: string;
    rationale: string;
    targetGroup: string;
  }>;
}

export interface AIPredictionExplanation {
  summary: string;
  driverNarrative: string;
  uncertaintyNote: string;
  recommendedActions: string[];
}
