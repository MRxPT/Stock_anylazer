import React, { useState } from 'react';
import axios from 'axios';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { Search, TrendingUp, TrendingDown, DollarSign, Activity, BarChart2 } from 'lucide-react';
import './index.css';

function App() {
  const [ticker, setTicker] = useState('AAPL');
  const [days, setDays] = useState(730);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [data, setData] = useState(null);

  const handlePredict = async (e) => {
    e.preventDefault();
    if (!ticker.trim()) return;

    setLoading(true);
    setError(null);
    setData(null);

    try {
      const response = await axios.post('http://localhost:8000/predict', {
        ticker: ticker.toUpperCase(),
        days_history: days
      });
      setData(response.data);
    } catch (err) {
      setError(
        err.response?.data?.detail || 
        err.message || 
        "Failed to connect to the backend server. Make sure it's running."
      );
    } finally {
      setLoading(false);
    }
  };

  const isPositive = data?.pct_change > 0;
  const trendColor = data?.trend === 'Bullish' ? 'text-success' : 'text-danger';

  return (
    <div className="dashboard-container">
      <header className="header">
        <h1>AI Stock Predictor Pro</h1>
        <p>LSTM-powered multi-indicator financial forecasting system</p>
      </header>

      <form className="search-section" onSubmit={handlePredict}>
        <div className="input-group">
          <label>Ticker Symbol</label>
          <div className="input-with-icon">
            <Search className="input-icon" size={20} />
            <input 
              type="text" 
              className="search-input" 
              placeholder="e.g. AAPL" 
              value={ticker}
              onChange={(e) => setTicker(e.target.value)}
              maxLength={5}
            />
          </div>
        </div>
        
        <div className="input-group">
          <label>History (Days)</label>
          <select 
            className="search-input select-input"
            value={days}
            onChange={(e) => setDays(Number(e.target.value))}
          >
            <option value={365}>1 Year</option>
            <option value={730}>2 Years</option>
            <option value={1095}>3 Years</option>
            <option value={1825}>5 Years</option>
          </select>
        </div>

        <button 
          type="submit" 
          className="predict-btn" 
          disabled={loading}
        >
          {loading ? (
            <span className="flex-center">
              <span className="loader"></span>
              <span className="ml-2">Analyzing...</span>
            </span>
          ) : (
            'Analyze & Predict'
          )}
        </button>
      </form>

      {error && (
        <div className="error-message">
          <Activity size={24} style={{ marginBottom: '0.5rem' }} />
          <p>{error}</p>
        </div>
      )}

      {data && (
        <div className="dashboard-content fade-in">
          <div className="results-grid">
            <div className="metric-card">
              <div className="metric-header">
                <span className="metric-label">Last Close Price</span>
                <DollarSign size={20} className="text-muted" />
              </div>
              <div className="metric-value">
                ${data.latest_close.toFixed(2)}
              </div>
            </div>

            <div className="metric-card highlight-card">
              <div className="metric-header">
                <span className="metric-label">AI Predicted Close (Next Day)</span>
                {isPositive ? <TrendingUp size={20} className="text-success" /> : <TrendingDown size={20} className="text-danger" />}
              </div>
              <div className={`metric-value ${isPositive ? 'positive' : 'negative'}`}>
                ${data.predicted_price.toFixed(2)}
              </div>
              <div className={`trend-badge ${data.trend.toLowerCase()}`}>
                {isPositive ? '+' : ''}{data.pct_change.toFixed(2)}% ({data.trend})
              </div>
            </div>

            <div className="metric-card">
              <div className="metric-header">
                <span className="metric-label">Model Confidence</span>
                <BarChart2 size={20} className="text-muted" />
              </div>
              <div className="metric-value">
                {data.confidence.toFixed(1)}%
              </div>
              <div className="progress-bar-bg mt-2">
                <div 
                  className="progress-bar-fill" 
                  style={{ width: `${data.confidence}%` }}
                ></div>
              </div>
            </div>

            <div className={`metric-card recommendation-card rec-${data.recommendation.toLowerCase()}`}>
              <div className="metric-header">
                <span className="metric-label">AI Action Signal</span>
                <Activity size={20} />
              </div>
              <div className="recommendation-action">
                {data.recommendation}
              </div>
            </div>
          </div>

          <div className="chart-container">
            <h3>Recent Price Action (30 Days)</h3>
            <div className="chart-wrapper">
              <ResponsiveContainer width="100%" height={400}>
                <LineChart data={data.history} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#ffffff15" vertical={false} />
                  <XAxis 
                    dataKey="date" 
                    stroke="#94a3b8" 
                    tick={{ fill: '#94a3b8', fontSize: 12 }} 
                    tickLine={false}
                    tickFormatter={(val) => {
                      const d = new Date(val);
                      return `${d.getMonth()+1}/${d.getDate()}`;
                    }}
                  />
                  <YAxis 
                    domain={['auto', 'auto']} 
                    stroke="#94a3b8" 
                    tick={{ fill: '#94a3b8' }} 
                    tickLine={false}
                    axisLine={false}
                    tickFormatter={(val) => `$${val.toFixed(0)}`}
                  />
                  <Tooltip 
                    contentStyle={{ backgroundColor: '#1e293b', border: '1px solid #334155', borderRadius: '8px', color: '#f8fafc' }}
                    itemStyle={{ color: '#e2e8f0' }}
                  />
                  <Legend wrapperStyle={{ paddingTop: '20px' }} />
                  <Line type="monotone" dataKey="close" name="Close Price" stroke="#6366f1" strokeWidth={3} dot={false} activeDot={{ r: 6, fill: '#6366f1', stroke: '#fff' }} />
                  <Line type="monotone" dataKey="ma50" name="50-Day MA" stroke="#f59e0b" strokeWidth={2} dot={false} />
                  {data.history[0]?.ma200 && (
                    <Line type="monotone" dataKey="ma200" name="200-Day MA" stroke="#10b981" strokeWidth={2} strokeDasharray="5 5" dot={false} />
                  )}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
