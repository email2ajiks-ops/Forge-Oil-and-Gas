import React, { useEffect, useRef } from 'react';
import Plotly from 'plotly.js-dist-min';

interface PlotlyChartProps {
  data: Plotly.Data[];
  layout?: Partial<Plotly.Layout>;
  config?: Partial<Plotly.Config>;
  className?: string;
  style?: React.CSSProperties;
  isDark: boolean;
}

export const CHART_COLORS = {
  orange: '#FF6B00',
  orangeVibrant: '#FF8C42',
  orangeSoft: '#FFF0E5',
  emerald: '#10B981',
  purple: '#8B5CF6',
  cyan: '#06B6D4',
  amber: '#F59E0B',
  rose: '#EF4444',
  charcoal: '#171717',
};

export const PlotlyChart: React.FC<PlotlyChartProps> = ({
  data,
  layout,
  config,
  className = '',
  style,
  isDark,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const textColor = isDark ? '#E5E7EB' : '#171717';
    const mutedColor = isDark ? '#9CA3AF' : '#52525B';
    const gridColor = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(23,23,23,0.07)';

    const baseLayout: Partial<Plotly.Layout> = {
      autosize: true,
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: {
        family: "'DM Sans', system-ui, sans-serif",
        color: textColor,
        size: 12,
      },
      margin: { t: 24, r: 20, b: 48, l: 52 },
      hoverlabel: {
        bgcolor: isDark ? '#1F2024' : '#171717',
        bordercolor: '#FF6B00',
        font: { color: '#FFFFFF', size: 12, family: "'DM Sans', sans-serif" },
      },
      xaxis: {
        gridcolor: gridColor,
        zerolinecolor: gridColor,
        tickfont: { color: mutedColor, size: 11 },
        title: { font: { color: mutedColor, size: 12 } },
        ...layout?.xaxis,
      },
      yaxis: {
        gridcolor: gridColor,
        zerolinecolor: gridColor,
        tickfont: { color: mutedColor, size: 11 },
        title: { font: { color: mutedColor, size: 12 } },
        ...layout?.yaxis,
      },
      ...layout,
    };

    const mergedConfig: Partial<Plotly.Config> = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
      ...config,
    };

    Plotly.react(el, data, baseLayout, mergedConfig);

    const observer = new ResizeObserver(() => {
      if (containerRef.current) {
        Plotly.Plots.resize(containerRef.current);
      }
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
    };
  }, [data, layout, config, isDark]);

  useEffect(() => {
    const el = containerRef.current;
    return () => {
      if (el) {
        Plotly.purge(el);
      }
    };
  }, []);

  return <div ref={containerRef} className={`w-full ${className}`} style={style} />;
};
