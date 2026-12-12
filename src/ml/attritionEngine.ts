import * as tf from '@tensorflow/tfjs';
import {
  EmployeePrediction,
  EmployeeRecord,
  FeatureWeightInfo,
  HorizonMetrics,
  LocalContribution,
  SimulatorProfileInput,
  SingleProfilePredictionResult,
  WhatIfAdjustments,
} from '../types/workforce';

// Strict feature lists: excludes Employee_ID, Record_Type, Snapshot_Date, Hire_Date,
// Exit_Date, Employment_Status, Attrition_Within_90_Days, Estimated_Replacement_Cost_CAD,
// and any protected attributes.
const NUMERIC_FEATURES: Array<{ key: keyof EmployeeRecord; label: string }> = [
  { key: 'Tenure_Months', label: 'Tenure (Months)' },
  { key: 'Annual_Salary_CAD', label: 'Annual Salary (CAD)' },
  { key: 'Overtime_Hours_Last_30_Days', label: 'Monthly Overtime (Hrs)' },
  { key: 'Workload_Score', label: 'Workload Score' },
  { key: 'Job_Satisfaction_Score', label: 'Job Satisfaction' },
  { key: 'Work_Life_Balance_Score', label: 'Work-Life Balance' },
  { key: 'Manager_Support_Score', label: 'Manager Support' },
  { key: 'Engagement_Score', label: 'Engagement Score' },
  { key: 'Performance_Rating', label: 'Performance Rating' },
  { key: 'Training_Hours_Last_90_Days', label: 'Training Hours (90d)' },
  { key: 'Absence_Days_Last_90_Days', label: 'Absence Days (90d)' },
  { key: 'Months_Since_Last_Promotion', label: 'Months Since Promotion' },
];

const CATEGORICAL_FEATURES: Array<{ key: keyof EmployeeRecord; label: string }> = [
  { key: 'Department', label: 'Department' },
  { key: 'Job_Role', label: 'Job Role' },
  { key: 'Work_Location', label: 'Work Location' },
  { key: 'Work_Arrangement', label: 'Work Arrangement' },
  { key: 'Shift_Pattern', label: 'Shift Pattern' },
  { key: 'Employment_Type', label: 'Employment Type' },
];

interface FittedPreprocessor {
  numericMedians: Record<string, number>;
  numericMeans: Record<string, number>;
  numericStds: Record<string, number>;
  categoricalModes: Record<string, string>;
  categoricalLevels: Record<string, { reference: string; dummies: string[] }>;
  featureNames: string[];
  featureLabels: string[];
}

interface TrainedHorizonModel {
  horizonDays: 30 | 60 | 90;
  supported: boolean;
  unsupportedReason?: string;
  weights: number[]; // length = featureNames.length
  bias: number;
  covMatrix: number[][]; // (d+1) x (d+1), bias first then weights
  metrics: HorizonMetrics;
}

export interface AttritionModelBundle {
  preprocessor: FittedPreprocessor;
  model90: TrainedHorizonModel;
  model60: TrainedHorizonModel;
  model30: TrainedHorizonModel;
  representativeProfile: SimulatorProfileInput;
  featureWeights90: FeatureWeightInfo[];
}

function computeMedian(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

function computeMode(values: string[]): string {
  if (values.length === 0) return 'Unknown';
  const counts = new Map<string, number>();
  for (const v of values) {
    counts.set(v, (counts.get(v) ?? 0) + 1);
  }
  let best = values[0];
  let bestCount = -1;
  for (const [k, c] of counts.entries()) {
    if (c > bestCount) {
      bestCount = c;
      best = k;
    }
  }
  return best;
}

function fitPreprocessor(trainRecords: EmployeeRecord[]): FittedPreprocessor {
  const numericMedians: Record<string, number> = {};
  const numericMeans: Record<string, number> = {};
  const numericStds: Record<string, number> = {};

  for (const { key } of NUMERIC_FEATURES) {
    const vals: number[] = [];
    for (const r of trainRecords) {
      const v = r[key];
      if (typeof v === 'number' && Number.isFinite(v)) {
        vals.push(v);
      }
    }
    const med = computeMedian(vals);
    numericMedians[key] = med;

    const imputed = trainRecords.map((r) => {
      const v = r[key];
      return typeof v === 'number' && Number.isFinite(v) ? v : med;
    });
    const mean = imputed.reduce((a, b) => a + b, 0) / Math.max(1, imputed.length);
    const variance =
      imputed.reduce((acc, val) => acc + (val - mean) ** 2, 0) / Math.max(1, imputed.length);
    const std = Math.sqrt(variance);
    numericMeans[key] = mean;
    numericStds[key] = std > 1e-6 ? std : 1;
  }

  const categoricalModes: Record<string, string> = {};
  const categoricalLevels: Record<string, { reference: string; dummies: string[] }> = {};

  for (const { key } of CATEGORICAL_FEATURES) {
    const rawVals = trainRecords
      .map((r) => String(r[key] ?? '').trim())
      .filter((s) => s.length > 0);
    const mode = computeMode(rawVals);
    categoricalModes[key] = mode;

    const unique = Array.from(new Set(rawVals)).sort();
    if (unique.length <= 1) {
      categoricalLevels[key] = { reference: unique[0] ?? mode, dummies: [] };
    } else {
      const reference = unique.includes(mode) ? mode : unique[0];
      const dummies = unique.filter((u) => u !== reference);
      categoricalLevels[key] = { reference, dummies };
    }
  }

  const featureNames: string[] = [];
  const featureLabels: string[] = [];

  for (const f of NUMERIC_FEATURES) {
    featureNames.push(f.key);
    featureLabels.push(f.label);
  }
  for (const f of CATEGORICAL_FEATURES) {
    const info = categoricalLevels[f.key];
    for (const d of info.dummies) {
      featureNames.push(`${f.key}::${d}`);
      featureLabels.push(`${f.label}: ${d}`);
    }
  }

  return {
    numericMedians,
    numericMeans,
    numericStds,
    categoricalModes,
    categoricalLevels,
    featureNames,
    featureLabels,
  };
}

function transformRow(
  record: Partial<Record<keyof EmployeeRecord, unknown>>,
  prep: FittedPreprocessor,
): number[] {
  const vec: number[] = [];
  for (const { key } of NUMERIC_FEATURES) {
    const raw = record[key];
    const num = typeof raw === 'number' && Number.isFinite(raw) ? raw : prep.numericMedians[key];
    vec.push((num - prep.numericMeans[key]) / prep.numericStds[key]);
  }
  for (const { key } of CATEGORICAL_FEATURES) {
    const rawStr = String(record[key] ?? '').trim();
    const val = rawStr.length > 0 ? rawStr : prep.categoricalModes[key];
    const { dummies } = prep.categoricalLevels[key];
    for (const d of dummies) {
      vec.push(val === d ? 1 : 0);
    }
  }
  return vec;
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

function invertMatrix(matrix: number[][]): number[][] {
  const n = matrix.length;
  const aug = matrix.map((row, i) => [
    ...row,
    ...Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  ]);

  for (let i = 0; i < n; i++) {
    let maxRow = i;
    for (let k = i + 1; k < n; k++) {
      if (Math.abs(aug[k][i]) > Math.abs(aug[maxRow][i])) {
        maxRow = k;
      }
    }
    [aug[i], aug[maxRow]] = [aug[maxRow], aug[i]];

    const pivot = Math.abs(aug[i][i]) < 1e-10 ? 1e-10 : aug[i][i];
    for (let j = i; j < 2 * n; j++) {
      aug[i][j] /= pivot;
    }
    for (let k = 0; k < n; k++) {
      if (k === i) continue;
      const factor = aug[k][i];
      for (let j = i; j < 2 * n; j++) {
        aug[k][j] -= factor * aug[i][j];
      }
    }
  }

  return aug.map((row) => row.slice(n));
}

function computeRocAuc(labels: number[], probs: number[]): number {
  const pairs = labels.map((y, i) => ({ y, p: probs[i] })).sort((a, b) => b.p - a.p);
  const totalPos = labels.filter((y) => y === 1).length;
  const totalNeg = labels.length - totalPos;
  if (totalPos === 0 || totalNeg === 0) return 0.5;

  let tp = 0;
  let fp = 0;
  let prevTpr = 0;
  let prevFpr = 0;
  let auc = 0;

  let i = 0;
  while (i < pairs.length) {
    const score = pairs[i].p;
    while (i < pairs.length && pairs[i].p === score) {
      if (pairs[i].y === 1) tp++;
      else fp++;
      i++;
    }
    const tpr = tp / totalPos;
    const fpr = fp / totalNeg;
    auc += ((fpr - prevFpr) * (tpr + prevTpr)) / 2;
    prevTpr = tpr;
    prevFpr = fpr;
  }
  return auc;
}

function evaluatePredictions(
  labels: number[],
  probs: number[],
  threshold = 0.5,
): {
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  rocAuc: number;
  confusionMatrix: { tp: number; fp: number; tn: number; fn: number };
} {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (let i = 0; i < labels.length; i++) {
    const pred = probs[i] >= threshold ? 1 : 0;
    const actual = labels[i];
    if (pred === 1 && actual === 1) tp++;
    else if (pred === 1 && actual === 0) fp++;
    else if (pred === 0 && actual === 0) tn++;
    else fn++;
  }
  const accuracy = (tp + tn) / Math.max(1, labels.length);
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const rocAuc = computeRocAuc(labels, probs);
  return {
    accuracy,
    precision,
    recall,
    f1,
    rocAuc,
    confusionMatrix: { tp, fp, tn, fn },
  };
}

async function trainSingleHorizonModel(
  horizonDays: 30 | 60 | 90,
  trainX: number[][],
  trainY: number[],
  testX: number[][],
  testY: number[],
  trainDateRange: [string, string],
  testDateRange: [string, string],
  supported: boolean,
  unsupportedReason?: string,
): Promise<TrainedHorizonModel> {
  const numFeatures = trainX[0]?.length ?? 0;

  if (!supported || trainX.length < 20 || testX.length < 5) {
    return {
      horizonDays,
      supported: false,
      unsupportedReason:
        unsupportedReason ?? 'Insufficient eligible records or exit timestamps for this forecast horizon.',
      weights: Array(numFeatures).fill(0),
      bias: 0,
      covMatrix: [],
      metrics: {
        horizonDays,
        supported: false,
        unsupportedReason:
          unsupportedReason ?? 'Insufficient eligible records or exit timestamps for this forecast horizon.',
        trainCount: trainX.length,
        testCount: testX.length,
        trainPositives: trainY.filter((y) => y === 1).length,
        testPositives: testY.filter((y) => y === 1).length,
        trainDateRange,
        testDateRange,
        accuracy: 0,
        precision: 0,
        recall: 0,
        f1: 0,
        rocAuc: 0,
        confusionMatrix: { tp: 0, fp: 0, tn: 0, fn: 0 },
      },
    };
  }

  const l2Lambda = 0.005;
  const posRate = Math.min(0.95, Math.max(0.05, trainY.reduce((a, b) => a + b, 0) / trainY.length));
  const initialBias = Math.log(posRate / (1 - posRate));

  const model = tf.sequential();
  model.add(
    tf.layers.dense({
      units: 1,
      inputShape: [numFeatures],
      activation: 'sigmoid',
      kernelRegularizer: tf.regularizers.l2({ l2: l2Lambda }),
      biasInitializer: tf.initializers.constant({ value: initialBias }),
      kernelInitializer: tf.initializers.zeros(),
    }),
  );

  model.compile({
    optimizer: tf.train.adam(0.06),
    loss: 'binaryCrossentropy',
  });

  const xTrainTensor = tf.tensor2d(trainX);
  const yTrainTensor = tf.tensor2d(trainY, [trainY.length, 1]);

  await model.fit(xTrainTensor, yTrainTensor, {
    epochs: 180,
    batchSize: trainX.length,
    shuffle: false,
    verbose: 0,
  });

  const layerWeights = model.layers[0].getWeights();
  const kernelData = Array.from(await layerWeights[0].data());
  const biasData = (await layerWeights[1].data())[0];

  xTrainTensor.dispose();
  yTrainTensor.dispose();
  model.dispose();

  // Compute asymptotic parameter covariance matrix Sigma = (X^T W X + lambda*I)^-1
  const dim = numFeatures + 1;
  const fisher: number[][] = Array.from({ length: dim }, () => Array(dim).fill(0));
  const ridge = Math.max(1e-2, l2Lambda * trainX.length);

  for (let i = 0; i < trainX.length; i++) {
    const row = trainX[i];
    let z = biasData;
    for (let j = 0; j < numFeatures; j++) {
      z += kernelData[j] * row[j];
    }
    const p = sigmoid(z);
    const w = p * (1 - p);

    // Augment row with 1 at index 0 for intercept
    fisher[0][0] += w;
    for (let j = 0; j < numFeatures; j++) {
      const wXj = w * row[j];
      fisher[0][j + 1] += wXj;
      fisher[j + 1][0] += wXj;
      for (let k = j; k < numFeatures; k++) {
        const val = wXj * row[k];
        fisher[j + 1][k + 1] += val;
        if (k !== j) fisher[k + 1][j + 1] += val;
      }
    }
  }

  for (let j = 1; j < dim; j++) {
    fisher[j][j] += ridge;
  }
  fisher[0][0] += 1e-4;

  const covMatrix = invertMatrix(fisher);

  // Predict on chronological test split
  const testProbs = testX.map((row) => {
    let z = biasData;
    for (let j = 0; j < numFeatures; j++) z += kernelData[j] * row[j];
    return sigmoid(z);
  });

  const evalStats = evaluatePredictions(testY, testProbs, 0.5);

  return {
    horizonDays,
    supported: true,
    weights: kernelData,
    bias: biasData,
    covMatrix,
    metrics: {
      horizonDays,
      supported: true,
      trainCount: trainX.length,
      testCount: testX.length,
      trainPositives: trainY.filter((y) => y === 1).length,
      testPositives: testY.filter((y) => y === 1).length,
      trainDateRange,
      testDateRange,
      ...evalStats,
    },
  };
}

function predictWithUncertainty(
  featureVec: number[],
  model: TrainedHorizonModel,
): { prob: number; se: number } {
  let z = model.bias;
  for (let j = 0; j < featureVec.length; j++) {
    z += model.weights[j] * featureVec[j];
  }
  const prob = sigmoid(z);

  if (model.covMatrix.length === 0) {
    return { prob, se: 0 };
  }

  // Delta method: Var(z) = x_aug^T * Cov * x_aug; SE(p) = p*(1-p)*sqrt(Var(z))
  const aug = [1, ...featureVec];
  let varZ = 0;
  for (let i = 0; i < aug.length; i++) {
    if (aug[i] === 0) continue;
    let rowDot = 0;
    const covRow = model.covMatrix[i];
    for (let j = 0; j < aug.length; j++) {
      if (aug[j] !== 0) {
        rowDot += covRow[j] * aug[j];
      }
    }
    varZ += aug[i] * rowDot;
  }
  const se = prob * (1 - prob) * Math.sqrt(Math.max(0, varZ));
  return { prob, se };
}

export async function trainWorkforceModels(
  eligibleHistorical: EmployeeRecord[],
  currentRecords: EmployeeRecord[],
): Promise<AttritionModelBundle> {
  await tf.setBackend('cpu');
  await tf.ready();

  // Chronological sort by Snapshot_Date ascending
  const sorted = [...eligibleHistorical].sort((a, b) =>
    a.Snapshot_Date.localeCompare(b.Snapshot_Date),
  );

  if (sorted.length < 30) {
    throw new Error(
      `Only ${sorted.length} eligible historical records available. At least 30 records with >=90 days follow-up are required to train models.`,
    );
  }

  const splitIdx = Math.max(20, Math.min(sorted.length - 5, Math.floor(sorted.length * 0.8)));
  const trainRecords = sorted.slice(0, splitIdx);
  const testRecords = sorted.slice(splitIdx);

  const trainDateRange: [string, string] = [
    trainRecords[0].Snapshot_Date,
    trainRecords[trainRecords.length - 1].Snapshot_Date,
  ];
  const testDateRange: [string, string] = [
    testRecords[0].Snapshot_Date,
    testRecords[testRecords.length - 1].Snapshot_Date,
  ];

  // Fit preprocessor STRICTLY on training split
  const preprocessor = fitPreprocessor(trainRecords);

  const trainX = trainRecords.map((r) => transformRow(r, preprocessor));
  const testX = testRecords.map((r) => transformRow(r, preprocessor));

  const trainY90 = trainRecords.map((r) => (r.Attrition_Within_90_Days === 1 ? 1 : 0));
  const testY90 = testRecords.map((r) => (r.Attrition_Within_90_Days === 1 ? 1 : 0));

  // Verify exit dates exist for positive exits to support 30-day & 60-day horizons
  const positivesMissingExitDate = sorted.filter(
    (r) => r.Attrition_Within_90_Days === 1 && (r.daysToExit === null || r.daysToExit < 0),
  ).length;

  const canSupportSubHorizons = positivesMissingExitDate === 0;
  const subUnsupportedReason = canSupportSubHorizons
    ? undefined
    : `${positivesMissingExitDate} positive historical exit record(s) lack valid Exit_Date values required for 30/60-day horizon modeling.`;

  const trainY60 = trainRecords.map((r) =>
    r.Attrition_Within_90_Days === 1 && r.daysToExit !== null && r.daysToExit <= 60 ? 1 : 0,
  );
  const testY60 = testRecords.map((r) =>
    r.Attrition_Within_90_Days === 1 && r.daysToExit !== null && r.daysToExit <= 60 ? 1 : 0,
  );

  const trainY30 = trainRecords.map((r) =>
    r.Attrition_Within_90_Days === 1 && r.daysToExit !== null && r.daysToExit <= 30 ? 1 : 0,
  );
  const testY30 = testRecords.map((r) =>
    r.Attrition_Within_90_Days === 1 && r.daysToExit !== null && r.daysToExit <= 30 ? 1 : 0,
  );

  const hasEnoughPos60 = trainY60.filter((y) => y === 1).length >= 5 && testY60.filter((y) => y === 1).length >= 1;
  const hasEnoughPos30 = trainY30.filter((y) => y === 1).length >= 5 && testY30.filter((y) => y === 1).length >= 1;

  const [model90, model60, model30] = await Promise.all([
    trainSingleHorizonModel(90, trainX, trainY90, testX, testY90, trainDateRange, testDateRange, true),
    trainSingleHorizonModel(
      60,
      trainX,
      trainY60,
      testX,
      testY60,
      trainDateRange,
      testDateRange,
      canSupportSubHorizons && hasEnoughPos60,
      subUnsupportedReason ?? (!hasEnoughPos60 ? 'Too few <=60-day exits in train/test splits.' : undefined),
    ),
    trainSingleHorizonModel(
      30,
      trainX,
      trainY30,
      testX,
      testY30,
      trainDateRange,
      testDateRange,
      canSupportSubHorizons && hasEnoughPos30,
      subUnsupportedReason ?? (!hasEnoughPos30 ? 'Too few <=30-day exits in train/test splits.' : undefined),
    ),
  ]);

  // Representative profile from current workforce (median numeric, mode categorical)
  const pool = currentRecords.length > 0 ? currentRecords : sorted;
  const repPrep = fitPreprocessor(pool);
  const representativeProfile: SimulatorProfileInput = {
    Department: repPrep.categoricalModes.Department,
    Job_Role:
      computeMode(
        pool
          .filter((r) => r.Department === repPrep.categoricalModes.Department)
          .map((r) => r.Job_Role),
      ) || repPrep.categoricalModes.Job_Role,
    Work_Location: repPrep.categoricalModes.Work_Location,
    Shift_Pattern: repPrep.categoricalModes.Shift_Pattern,
    Work_Arrangement: repPrep.categoricalModes.Work_Arrangement,
    Employment_Type: repPrep.categoricalModes.Employment_Type,
    Annual_Salary_CAD: Math.round(repPrep.numericMedians.Annual_Salary_CAD),
    Tenure_Months: Math.round(repPrep.numericMedians.Tenure_Months),
    Overtime_Hours_Last_30_Days: Math.round(repPrep.numericMedians.Overtime_Hours_Last_30_Days),
    Workload_Score: Math.round(repPrep.numericMedians.Workload_Score),
    Job_Satisfaction_Score: Math.round(repPrep.numericMedians.Job_Satisfaction_Score),
    Work_Life_Balance_Score: Math.round(repPrep.numericMedians.Work_Life_Balance_Score),
    Manager_Support_Score: Math.round(repPrep.numericMedians.Manager_Support_Score),
    Engagement_Score: Math.round(repPrep.numericMedians.Engagement_Score),
    Performance_Rating: Math.round(repPrep.numericMedians.Performance_Rating),
    Training_Hours_Last_90_Days: Math.round(repPrep.numericMedians.Training_Hours_Last_90_Days),
    Months_Since_Last_Promotion: Math.round(repPrep.numericMedians.Months_Since_Last_Promotion),
    Absence_Days_Last_90_Days: Math.round(repPrep.numericMedians.Absence_Days_Last_90_Days),
  };

  const featureWeights90: FeatureWeightInfo[] = preprocessor.featureNames
    .map((name, idx) => {
      const w = model90.weights[idx] ?? 0;
      return {
        featureName: name,
        displayName: preprocessor.featureLabels[idx],
        coefficient: w,
        oddsRatio: Math.exp(w),
        direction: (w >= 0 ? 'risk' : 'protective') as 'risk' | 'protective',
      };
    })
    .sort((a, b) => Math.abs(b.coefficient) - Math.abs(a.coefficient));

  return {
    preprocessor,
    model90,
    model60,
    model30,
    representativeProfile,
    featureWeights90,
  };
}

export function applyWhatIfAdjustments(
  record: EmployeeRecord,
  adj?: WhatIfAdjustments,
): Partial<Record<keyof EmployeeRecord, unknown>> {
  if (!adj) return record;
  const salary = (record.Annual_Salary_CAD ?? 100000) * (1 + adj.salaryIncreasePct / 100);
  const overtime = Math.max(0, (record.Overtime_Hours_Last_30_Days ?? 0) - adj.overtimeReductionHours);
  const satisfaction = Math.min(5, Math.max(1, (record.Job_Satisfaction_Score ?? 3) + adj.satisfactionBoost));
  const workload = Math.min(5, Math.max(1, (record.Workload_Score ?? 3) - adj.workloadReduction));
  const support = Math.min(5, Math.max(1, (record.Manager_Support_Score ?? 3) + adj.managerSupportBoost));
  return {
    ...record,
    Annual_Salary_CAD: salary,
    Overtime_Hours_Last_30_Days: overtime,
    Job_Satisfaction_Score: satisfaction,
    Workload_Score: workload,
    Manager_Support_Score: support,
  };
}

export function predictWorkforce(
  records: EmployeeRecord[],
  bundle: AttritionModelBundle,
  adjustments?: WhatIfAdjustments,
): EmployeePrediction[] {
  return records.map((rec) => {
    const adjusted = applyWhatIfAdjustments(rec, adjustments);
    const vec = transformRow(adjusted, bundle.preprocessor);
    const p90 = predictWithUncertainty(vec, bundle.model90);
    const p60 = bundle.model60.supported ? predictWithUncertainty(vec, bundle.model60) : null;
    const p30 = bundle.model30.supported ? predictWithUncertainty(vec, bundle.model30) : null;

    // Replacement cost scales proportionally if salary is adjusted in what-if simulation
    const baseCost = rec.Estimated_Replacement_Cost_CAD ?? (rec.Annual_Salary_CAD ?? 100000) * 0.45;
    const scaledCost = adjustments
      ? baseCost * (1 + adjustments.salaryIncreasePct / 100)
      : baseCost;

    return {
      employeeId: rec.Employee_ID,
      department: rec.Department,
      jobRole: rec.Job_Role,
      workLocation: rec.Work_Location,
      replacementCostCAD: scaledCost,
      prob90: p90.prob,
      se90: p90.se,
      prob60: p60 ? p60.prob : null,
      se60: p60 ? p60.se : null,
      prob30: p30 ? p30.prob : null,
      se30: p30 ? p30.se : null,
    };
  });
}

export function summarizeWorkforcePredictions(preds: EmployeePrediction[]) {
  const sum90 = preds.reduce((a, p) => a + p.prob90, 0);
  const bernoulliVar90 = preds.reduce((a, p) => a + p.prob90 * (1 - p.prob90), 0);
  const paramSeSum90 = preds.reduce((a, p) => a + p.se90, 0);
  const totalSd90 = Math.sqrt(bernoulliVar90 + paramSeSum90 ** 2 * 0.25);

  const cost90 = preds.reduce((a, p) => a + p.prob90 * p.replacementCostCAD, 0);
  const avgCost = preds.length > 0 ? preds.reduce((a, p) => a + p.replacementCostCAD, 0) / preds.length : 0;

  const has60 = preds.every((p) => p.prob60 !== null);
  const sum60 = has60 ? preds.reduce((a, p) => a + (p.prob60 ?? 0), 0) : null;
  const cost60 = has60 ? preds.reduce((a, p) => a + (p.prob60 ?? 0) * p.replacementCostCAD, 0) : null;
  const sd60 = has60
    ? Math.sqrt(
        preds.reduce((a, p) => a + (p.prob60 ?? 0) * (1 - (p.prob60 ?? 0)), 0) +
          preds.reduce((a, p) => a + (p.se60 ?? 0), 0) ** 2 * 0.25,
      )
    : null;

  const has30 = preds.every((p) => p.prob30 !== null);
  const sum30 = has30 ? preds.reduce((a, p) => a + (p.prob30 ?? 0), 0) : null;
  const cost30 = has30 ? preds.reduce((a, p) => a + (p.prob30 ?? 0) * p.replacementCostCAD, 0) : null;
  const sd30 = has30
    ? Math.sqrt(
        preds.reduce((a, p) => a + (p.prob30 ?? 0) * (1 - (p.prob30 ?? 0)), 0) +
          preds.reduce((a, p) => a + (p.se30 ?? 0), 0) ** 2 * 0.25,
      )
    : null;

  return {
    expected90: sum90,
    ci90: [Math.max(0, sum90 - 1.96 * totalSd90), Math.min(preds.length, sum90 + 1.96 * totalSd90)] as [number, number],
    cost90,
    costCi90: [
      Math.max(0, sum90 - 1.96 * totalSd90) * avgCost,
      Math.min(preds.length, sum90 + 1.96 * totalSd90) * avgCost,
    ] as [number, number],
    expected60: sum60,
    ci60:
      sum60 !== null && sd60 !== null
        ? ([Math.max(0, sum60 - 1.96 * sd60), Math.min(preds.length, sum60 + 1.96 * sd60)] as [number, number])
        : null,
    cost60,
    expected30: sum30,
    ci30:
      sum30 !== null && sd30 !== null
        ? ([Math.max(0, sum30 - 1.96 * sd30), Math.min(preds.length, sum30 + 1.96 * sd30)] as [number, number])
        : null,
    cost30,
  };
}

export function computeProbabilitySurface(bundle: AttritionModelBundle) {
  const overtimeValues = Array.from({ length: 16 }, (_, i) => i * 2); // 0 to 30
  const satisfactionValues = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5];

  const zMatrix: number[][] = satisfactionValues.map((sat) =>
    overtimeValues.map((ot) => {
      const profile: SimulatorProfileInput = {
        ...bundle.representativeProfile,
        Overtime_Hours_Last_30_Days: ot,
        Job_Satisfaction_Score: sat,
      };
      const vec = transformRow(profile, bundle.preprocessor);
      const { prob } = predictWithUncertainty(vec, bundle.model90);
      return Number((prob * 100).toFixed(2));
    }),
  );

  return {
    xOvertime: overtimeValues,
    ySatisfaction: satisfactionValues,
    zProbabilityPct: zMatrix,
  };
}

export function predictSingleProfile(
  profile: SimulatorProfileInput,
  bundle: AttritionModelBundle,
): SingleProfilePredictionResult {
  const vec = transformRow(profile, bundle.preprocessor);
  const res90 = predictWithUncertainty(vec, bundle.model90);
  const res60 = bundle.model60.supported ? predictWithUncertainty(vec, bundle.model60) : null;
  const res30 = bundle.model30.supported ? predictWithUncertainty(vec, bundle.model30) : null;

  const ci90: [number, number] = [
    Math.max(0, res90.prob - 1.96 * res90.se),
    Math.min(1, res90.prob + 1.96 * res90.se),
  ];
  const ci60: [number, number] | null = res60
    ? [Math.max(0, res60.prob - 1.96 * res60.se), Math.min(1, res60.prob + 1.96 * res60.se)]
    : null;
  const ci30: [number, number] | null = res30
    ? [Math.max(0, res30.prob - 1.96 * res30.se), Math.min(1, res30.prob + 1.96 * res30.se)]
    : null;

  // Incremental resignation time window using differences between cumulative probabilities
  let windowProbs: SingleProfilePredictionResult['windowProbs'] = null;
  if (res30 !== null && res60 !== null) {
    let p30 = res30.prob;
    let p60 = res60.prob;
    let p90 = res90.prob;
    let monotonicityAdjusted = false;
    if (p60 < p30 || p90 < p60) {
      monotonicityAdjusted = true;
      p60 = Math.max(p30, p60);
      p90 = Math.max(p60, p90);
    }
    const days0to30 = p30;
    const days31to60 = Math.max(0, p60 - p30);
    const days61to90 = Math.max(0, p90 - p60);
    const beyond90 = Math.max(0, 1 - p90);

    let mostLikelyWindow = 'Beyond 90 days (likely retained)';
    if (p90 >= 0.5) {
      const windows = [
        { label: 'Days 1–30', val: days0to30 },
        { label: 'Days 31–60', val: days31to60 },
        { label: 'Days 61–90', val: days61to90 },
      ].sort((a, b) => b.val - a.val);
      mostLikelyWindow = `${windows[0].label} (highest within-90d incremental share)`;
    } else {
      const windows = [
        { label: 'Days 1–30', val: days0to30 },
        { label: 'Days 31–60', val: days31to60 },
        { label: 'Days 61–90', val: days61to90 },
      ].sort((a, b) => b.val - a.val);
      mostLikelyWindow = `Retention favored (>90d); highest within-90d share is ${windows[0].label}`;
    }

    windowProbs = {
      days0to30,
      days31to60,
      days61to90,
      beyond90,
      mostLikelyWindow,
      monotonicityAdjusted,
    };
  }

  // Local feature contributions w_j * x_j
  const rawFormatValue = (featureName: string): string => {
    if (featureName.includes('::')) {
      return featureName.split('::')[1];
    }
    const val = profile[featureName as keyof SimulatorProfileInput];
    if (featureName === 'Annual_Salary_CAD') return `$${Number(val).toLocaleString('en-CA')} CAD`;
    if (featureName === 'Overtime_Hours_Last_30_Days') return `${val} hrs/mo`;
    if (featureName === 'Tenure_Months' || featureName === 'Months_Since_Last_Promotion') return `${val} mo`;
    if (featureName === 'Training_Hours_Last_90_Days') return `${val} hrs`;
    if (featureName === 'Absence_Days_Last_90_Days') return `${val} days`;
    return String(val);
  };

  const contributions: LocalContribution[] = bundle.preprocessor.featureNames
    .map((name, i) => {
      const contrib = bundle.model90.weights[i] * vec[i];
      return {
        featureName: name,
        displayName: bundle.preprocessor.featureLabels[i],
        logOddsContribution: contrib,
        direction: (contrib >= 0 ? 'increases_risk' : 'reduces_risk') as 'increases_risk' | 'reduces_risk',
        userValueLabel: rawFormatValue(name),
      };
    })
    .filter((c) => Math.abs(c.logOddsContribution) > 0.01)
    .sort((a, b) => Math.abs(b.logOddsContribution) - Math.abs(a.logOddsContribution));

  // Tailored supportive interventions
  const interventions: SingleProfilePredictionResult['interventions'] = [];
  if (profile.Overtime_Hours_Last_30_Days >= 18 || profile.Workload_Score >= 4) {
    interventions.push({
      title: 'Rebalance Overtime & Shift Coverage',
      detail: `Overtime is ${profile.Overtime_Hours_Last_30_Days} hrs/mo with workload ${profile.Workload_Score}/5. Redistributing peak tasks or adding temporary rotational relief can ease fatigue.`,
      priority: 'High',
    });
  }
  if (profile.Job_Satisfaction_Score <= 2 || profile.Engagement_Score < 60) {
    interventions.push({
      title: 'Structured Stay Conversation & Role Alignment',
      detail: `Job satisfaction (${profile.Job_Satisfaction_Score}/5) and engagement (${profile.Engagement_Score}/100) suggest addressing role friction, autonomy, and day-to-day blockers.`,
      priority: 'High',
    });
  }
  if (profile.Manager_Support_Score <= 2) {
    interventions.push({
      title: 'Strengthen Manager Check-Ins & Coaching',
      detail: `Manager support is rated ${profile.Manager_Support_Score}/5. Weekly 1:1 coaching and clearer operational prioritization can improve perceived backing.`,
      priority: 'Medium',
    });
  }
  if (profile.Months_Since_Last_Promotion >= 36) {
    interventions.push({
      title: 'Career Progression & Development Review',
      detail: `${profile.Months_Since_Last_Promotion} months since last promotion. Outline transparent skill milestones, lateral growth, or compensation band progression.`,
      priority: 'Medium',
    });
  }
  if (profile.Training_Hours_Last_90_Days < 15) {
    interventions.push({
      title: 'Targeted Technical & Safety Upskilling',
      detail: `Recent training is ${profile.Training_Hours_Last_90_Days} hrs/90d. Expanding technical certifications or mentorship strengthens long-term commitment.`,
      priority: 'Preventive',
    });
  }
  if (interventions.length === 0) {
    interventions.push({
      title: 'Maintain Positive Retention Conditions',
      detail: 'Current profile reflects balanced workload and supportive conditions. Continue regular recognition, periodic compensation benchmarking, and growth dialogue.',
      priority: 'Preventive',
    });
  }

  return {
    prob30: res30 ? res30.prob : null,
    prob60: res60 ? res60.prob : null,
    prob90: res90.prob,
    ci90,
    ci60,
    ci30,
    stayProb30: res30 ? 1 - res30.prob : null,
    stayProb60: res60 ? 1 - res60.prob : null,
    stayProb90: 1 - res90.prob,
    windowProbs,
    topDrivers: contributions.slice(0, 6),
    interventions,
  };
}
