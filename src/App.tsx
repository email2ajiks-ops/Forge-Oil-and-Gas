/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  Cpu,
  Flame,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  Sliders,
  Sun,
  Upload,
  X,
} from 'lucide-react';
import { loadDefaultWorkforceDataset, parseWorkforceCSV } from './data/csvParser';
import { AttritionModelBundle, trainWorkforceModels } from './ml/attritionEngine';
import { AttritionSimulator } from './pages/AttritionSimulator';
import { ExecutiveDashboard } from './pages/ExecutiveDashboard';
import { PredictiveAnalytics } from './pages/PredictiveAnalytics';
import { WorkforceDataset } from './types/workforce';

type NavPage = 'executive' | 'predictive' | 'simulator';

const NAV_ITEMS: Array<{ id: NavPage; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: 'executive', label: 'Executive Dashboard', icon: BarChart3 },
  { id: 'predictive', label: 'Predictive Analytics', icon: Cpu },
  { id: 'simulator', label: 'Employee Attrition Simulator', icon: Sliders },
];

export default function App() {
  const [activePage, setActivePage] = useState<NavPage>('executive');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [isDark, setIsDark] = useState<boolean>(() => {
    try {
      return localStorage.getItem('forge-theme') === 'dark';
    } catch {
      return false;
    }
  });

  const [dataset, setDataset] = useState<WorkforceDataset | null>(null);
  const [modelBundle, setModelBundle] = useState<AttritionModelBundle | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Sync theme class with document.documentElement and localStorage
  useEffect(() => {
    const root = document.documentElement;
    if (isDark) {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    try {
      localStorage.setItem('forge-theme', isDark ? 'dark' : 'light');
    } catch {
      // ignore storage quota errors
    }
  }, [isDark]);

  const initializeDatasetAndModels = useCallback(async (loaded: WorkforceDataset) => {
    setLoading(true);
    setError(null);
    try {
      const bundle = await trainWorkforceModels(loaded.eligibleHistorical90, loaded.current);
      setDataset(loaded);
      setModelBundle(bundle);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to train predictive models on dataset.');
    } finally {
      setLoading(false);
    }
  }, []);

  const loadDefaultData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const ds = await loadDefaultWorkforceDataset();
      await initializeDatasetAndModels(ds);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load default dataset.');
      setLoading(false);
    }
  }, [initializeDatasetAndModels]);

  useEffect(() => {
    loadDefaultData();
  }, [loadDefaultData]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      setLoading(true);
      setError(null);
      const text = await file.text();
      const parsed = parseWorkforceCSV(text, file.name);
      await initializeDatasetAndModels(parsed);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Invalid CSV file.');
      setLoading(false);
    } finally {
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const activeNavTitle = NAV_ITEMS.find((i) => i.id === activePage)?.label ?? 'Executive Dashboard';

  return (
    <div className="min-h-screen flex bg-[#F8F9FC] dark:bg-[#0D0D0F] text-[#171717] dark:text-[#F5F5F7] transition-colors duration-200">
      {/* Mobile Sidebar Backdrop */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/50 lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      {/* Collapsible Sidebar (Exactly 3 navigation items) */}
      <aside
        className={`fixed lg:sticky top-0 left-0 z-50 h-screen flex flex-col bg-[#171717] text-white border-r border-neutral-800 transition-all duration-200 shrink-0 ${
          mobileMenuOpen ? 'translate-x-0' : '-translate-x-full lg:translate-x-0'
        } ${sidebarCollapsed ? 'lg:w-[76px]' : 'w-64'}`}
      >
        <div className="h-16 px-4 flex items-center justify-between border-b border-neutral-800">
          <div className="flex items-center gap-2.5 overflow-hidden">
            <div className="w-9 h-9 rounded-lg bg-[#FF6B00] flex items-center justify-center shrink-0">
              <Flame className="w-5 h-5 text-white" />
            </div>
            {!sidebarCollapsed && (
              <div className="min-w-0">
                <span className="block font-display text-sm font-bold tracking-tight whitespace-nowrap truncate">
                  Forge Oil &amp; Gas
                </span>
                <span className="block text-[11px] text-neutral-400 whitespace-nowrap truncate">
                  Workforce Intelligence
                </span>
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            className="lg:hidden p-1.5 text-neutral-400 hover:text-white cursor-pointer"
            aria-label="Close navigation menu"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <nav className="flex-1 p-3 space-y-1.5" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setActivePage(item.id);
                  setMobileMenuOpen(false);
                }}
                title={sidebarCollapsed ? item.label : undefined}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-colors cursor-pointer ${
                  isActive
                    ? 'bg-[#FF6B00] text-white'
                    : 'text-neutral-300 hover:bg-neutral-800 hover:text-white'
                } ${sidebarCollapsed ? 'lg:justify-center lg:px-0' : ''}`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                {!sidebarCollapsed && (
                  <span className="whitespace-nowrap truncate">{item.label}</span>
                )}
              </button>
            );
          })}
        </nav>

        {!sidebarCollapsed && (
          <div className="p-4 border-t border-neutral-800 text-[11px] text-neutral-400 space-y-1">
            <p className="font-medium text-neutral-300">Calgary HQ · Alberta</p>
            <p>Snapshot: 1 Dec 2026</p>
            {dataset && (
              <p className="font-mono tabular-nums text-neutral-400">
                {dataset.current.length} Active · {dataset.historical.length} Hist · {dataset.recentExits.length} Exits
              </p>
            )}
          </div>
        )}
      </aside>

      {/* Main Content Shell */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Header */}
        <header className="sticky top-0 z-30 h-16 px-4 sm:px-6 bg-white/95 dark:bg-[#171717]/95 backdrop-blur border-b border-neutral-200 dark:border-neutral-800 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-2 rounded-lg border border-neutral-200 dark:border-neutral-700 text-neutral-700 dark:text-neutral-200 cursor-pointer"
              aria-label="Open navigation menu"
            >
              <Menu className="w-4 h-4" />
            </button>

            <button
              type="button"
              onClick={() => setSidebarCollapsed((c) => !c)}
              className="hidden lg:inline-flex p-2 rounded-lg border border-neutral-200 dark:border-neutral-700 text-neutral-600 dark:text-neutral-300 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors cursor-pointer"
              aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            >
              {sidebarCollapsed ? (
                <PanelLeftOpen className="w-4 h-4" />
              ) : (
                <PanelLeftClose className="w-4 h-4" />
              )}
            </button>

            <div className="min-w-0">
              <h1 className="font-display text-base sm:text-lg font-bold tracking-tight text-[#171717] dark:text-white truncate">
                {activeNavTitle}
              </h1>
            </div>
          </div>

          {/* Header Controls: CSV Upload, Refresh Dataset, Theme Toggle */}
          <div className="flex items-center gap-2 sm:gap-2.5 shrink-0">
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              onChange={handleFileUpload}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-neutral-200 dark:border-neutral-700 bg-white dark:bg-[#222226] text-[#171717] dark:text-neutral-100 hover:border-[#FF6B00] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Upload className="w-3.5 h-3.5 text-[#FF6B00]" />
              <span className="hidden sm:inline">Upload CSV</span>
            </button>

            <button
              type="button"
              onClick={loadDefaultData}
              disabled={loading}
              title="Reload default dataset & retrain models"
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg border border-neutral-200 dark:border-neutral-700 bg-white dark:bg-[#222226] text-[#171717] dark:text-neutral-100 hover:border-[#FF6B00] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin text-[#FF6B00]' : ''}`} />
              <span className="hidden md:inline">Refresh</span>
            </button>

            <button
              type="button"
              onClick={() => setIsDark((d) => !d)}
              aria-label={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg bg-[#171717] dark:bg-white text-white dark:text-[#171717] hover:opacity-90 transition-opacity whitespace-nowrap shrink-0 cursor-pointer"
            >
              {isDark ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
              <span className="hidden sm:inline">{isDark ? 'Light' : 'Dark'}</span>
            </button>
          </div>
        </header>

        {/* Main Viewport */}
        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1600px] w-full mx-auto space-y-5">
          {/* Validation Errors / Warnings */}
          {error && (
            <div className="rounded-xl border border-red-300 dark:border-red-900 bg-red-50 dark:bg-red-950/35 p-4 flex items-start justify-between gap-4">
              <div className="flex items-start gap-3 text-sm text-red-800 dark:text-red-200">
                <AlertTriangle className="w-5 h-5 text-red-600 dark:text-red-400 shrink-0 mt-0.5" />
                <div>
                  <p className="font-semibold">Dataset or Model Error</p>
                  <p className="text-xs mt-0.5">{error}</p>
                </div>
              </div>
              <button
                type="button"
                onClick={loadDefaultData}
                className="px-3 py-1.5 text-xs font-semibold rounded-lg bg-red-600 text-white hover:bg-red-700 shrink-0 cursor-pointer"
              >
                Restore Default CSV
              </button>
            </div>
          )}

          {dataset && dataset.warnings.length > 0 && (
            <div className="rounded-xl border border-amber-200 dark:border-amber-900/50 bg-amber-50 dark:bg-amber-950/25 px-4 py-3 text-xs text-amber-800 dark:text-amber-200 flex items-start gap-2.5">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <div className="space-y-0.5">
                {dataset.warnings.map((w, idx) => (
                  <p key={idx}>{w}</p>
                ))}
              </div>
            </div>
          )}

          {loading ? (
            <div className="space-y-6">
              <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-6">
                <div className="flex items-center gap-3">
                  <RefreshCw className="w-5 h-5 text-[#FF6B00] animate-spin" />
                  <div>
                    <p className="text-sm font-semibold text-[#171717] dark:text-white">
                      Loading workforce records &amp; training predictive models...
                    </p>
                    <p className="text-xs text-neutral-500 dark:text-neutral-400">
                      Splitting historical cohorts chronologically, fitting scalers on training data, and evaluating 30/60/90-day horizons
                    </p>
                  </div>
                </div>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 animate-pulse">
                {Array.from({ length: 4 }).map((_, i) => (
                  <div
                    key={i}
                    className="h-28 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717]"
                  />
                ))}
              </div>
            </div>
          ) : (
            dataset &&
            modelBundle && (
              <>
                {activePage === 'executive' && (
                  <ExecutiveDashboard
                    dataset={dataset}
                    modelBundle={modelBundle}
                    isDark={isDark}
                  />
                )}
                {activePage === 'predictive' && (
                  <PredictiveAnalytics
                    dataset={dataset}
                    modelBundle={modelBundle}
                    isDark={isDark}
                  />
                )}
                {activePage === 'simulator' && (
                  <AttritionSimulator
                    dataset={dataset}
                    modelBundle={modelBundle}
                    isDark={isDark}
                  />
                )}
              </>
            )
          )}
        </main>
      </div>
    </div>
  );
}
