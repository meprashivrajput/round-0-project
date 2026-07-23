import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 150

# ---------- Load ----------
trades = pd.read_csv('/mnt/user-data/uploads/historical_data.csv')
fg = pd.read_csv('/mnt/user-data/uploads/fear_greed_index.csv')

trades['dt'] = pd.to_datetime(trades['Timestamp IST'], format='%d-%m-%Y %H:%M')
trades['date'] = trades['dt'].dt.date
fg['date'] = pd.to_datetime(fg['date']).dt.date

# ---------- Merge ----------
merged = trades.merge(fg[['date', 'classification', 'value']], on='date', how='left')
print("Trades without sentiment match:", merged['classification'].isna().sum(), "of", len(merged))
merged = merged.dropna(subset=['classification'])

# Simplify to two-way sentiment bucket too
def bucket(c):
    if c in ['Extreme Fear', 'Fear']:
        return 'Fear'
    elif c in ['Extreme Greed', 'Greed']:
        return 'Greed'
    else:
        return 'Neutral'
merged['sentiment_bucket'] = merged['classification'].apply(bucket)

merged.to_csv('/home/claude/merged.csv', index=False)
print(merged.shape)
print(merged['classification'].value_counts())

# ============================================================
# 1. Overall PnL by sentiment classification
# ============================================================
pnl_by_class = merged.groupby('classification')['Closed PnL'].agg(['sum','mean','median','count'])
order = ['Extreme Fear','Fear','Neutral','Greed','Extreme Greed']
pnl_by_class = pnl_by_class.reindex(order)
print("\n=== PnL by Sentiment Classification ===")
print(pnl_by_class)

# ============================================================
# 2. Win rate by sentiment
# ============================================================
merged['is_win'] = merged['Closed PnL'] > 0
merged['is_closed_trade'] = merged['Closed PnL'] != 0  # only trades that realized PnL
closed = merged[merged['is_closed_trade']]
winrate = closed.groupby('classification')['is_win'].mean().reindex(order) * 100
print("\n=== Win Rate % by Sentiment (closed-PnL trades only) ===")
print(winrate)

# ============================================================
# 3. Trading volume (Size USD) by sentiment
# ============================================================
vol_by_class = merged.groupby('classification')['Size USD'].agg(['sum','mean','count']).reindex(order)
print("\n=== Volume by Sentiment ===")
print(vol_by_class)

# ============================================================
# 4. Long vs Short behavior by sentiment
# ============================================================
long_short = merged[merged['Direction'].isin(['Open Long','Open Short'])]
ls_ct = pd.crosstab(long_short['classification'], long_short['Direction'], normalize='index').reindex(order) * 100
print("\n=== Open Long vs Open Short % by Sentiment ===")
print(ls_ct)

# ============================================================
# 5. Average leverage/size proxy: Size USD per trade by direction & sentiment
# ============================================================
avg_size = merged.groupby(['classification','Direction'])['Size USD'].mean().unstack()
print("\n=== Avg Trade Size USD by Sentiment & Direction ===")
print(avg_size)

# ============================================================
# 6. Top / bottom performing accounts overall
# ============================================================
acct_pnl = merged.groupby('Account')['Closed PnL'].sum().sort_values(ascending=False)
print("\n=== Top 5 Accounts by Total PnL ===")
print(acct_pnl.head())
print("\n=== Bottom 5 Accounts by Total PnL ===")
print(acct_pnl.tail())

# ============================================================
# 7. Account performance: does each account do better in fear or greed?
# ============================================================
acct_sent_pnl = merged.groupby(['Account','sentiment_bucket'])['Closed PnL'].sum().unstack(fill_value=0)
acct_sent_pnl['better_in'] = acct_sent_pnl.apply(
    lambda r: 'Fear' if r.get('Fear',0) > r.get('Greed',0) else 'Greed', axis=1)
print("\n=== Accounts performing better in Fear vs Greed ===")
print(acct_sent_pnl['better_in'].value_counts())

# ============================================================
# 8. Coin-level: most traded coins overall & by sentiment
# ============================================================
top_coins = merged['Coin'].value_counts().head(10)
print("\n=== Top 10 Traded Coins (by # trades) ===")
print(top_coins)

coin_pnl = merged.groupby('Coin')['Closed PnL'].sum().sort_values(ascending=False)
print("\n=== Top 5 Coins by Total PnL ===")
print(coin_pnl.head())
print("\n=== Bottom 5 Coins by Total PnL ===")
print(coin_pnl.tail())

# ============================================================
# 9. Daily aggregated view -- avg sentiment value vs daily PnL
# ============================================================
daily = merged.groupby('date').agg(
    daily_pnl=('Closed PnL','sum'),
    daily_volume=('Size USD','sum'),
    n_trades=('Closed PnL','count'),
    sentiment_value=('value','mean')
).reset_index()
corr = daily[['daily_pnl','daily_volume','n_trades','sentiment_value']].corr()
print("\n=== Daily-level Correlation Matrix ===")
print(corr)

# ============================================================
# CHARTS
# ============================================================
colors = {'Extreme Fear':'#8B0000','Fear':'#E74C3C','Neutral':'#95A5A6','Greed':'#2ECC71','Extreme Greed':'#145A32'}
palette = [colors[c] for c in order]

# Chart 1: Total & Avg PnL by sentiment
fig, axes = plt.subplots(1, 2, figsize=(13,5))
axes[0].bar(pnl_by_class.index, pnl_by_class['sum'], color=palette)
axes[0].set_title('Total Closed PnL by Market Sentiment')
axes[0].set_ylabel('Total Closed PnL (USD)')
axes[0].tick_params(axis='x', rotation=30)
axes[1].bar(pnl_by_class.index, pnl_by_class['mean'], color=palette)
axes[1].set_title('Average Closed PnL per Trade by Market Sentiment')
axes[1].set_ylabel('Avg Closed PnL (USD)')
axes[1].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig('/home/claude/charts/01_pnl_by_sentiment.png')
plt.close()

# Chart 2: Win rate by sentiment
fig, ax = plt.subplots(figsize=(7,5))
ax.bar(winrate.index, winrate.values, color=palette)
ax.set_title('Win Rate (%) by Market Sentiment')
ax.set_ylabel('Win Rate %')
ax.tick_params(axis='x', rotation=30)
ax.axhline(50, color='black', linestyle='--', linewidth=1)
plt.tight_layout()
plt.savefig('/home/claude/charts/02_winrate_by_sentiment.png')
plt.close()

# Chart 3: Volume by sentiment
fig, ax = plt.subplots(figsize=(7,5))
ax.bar(vol_by_class.index, vol_by_class['sum']/1e6, color=palette)
ax.set_title('Total Trading Volume by Market Sentiment')
ax.set_ylabel('Volume (Million USD)')
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig('/home/claude/charts/03_volume_by_sentiment.png')
plt.close()

# Chart 4: Long vs short % by sentiment
fig, ax = plt.subplots(figsize=(8,5))
ls_ct.plot(kind='bar', stacked=True, ax=ax, color=['#2ECC71','#E74C3C'])
ax.set_title('Open Long vs Open Short (%) by Market Sentiment')
ax.set_ylabel('% of Opening Trades')
ax.tick_params(axis='x', rotation=30)
ax.legend(title='Direction')
plt.tight_layout()
plt.savefig('/home/claude/charts/04_long_short_by_sentiment.png')
plt.close()

# Chart 5: Daily sentiment value vs daily PnL time series
fig, ax1 = plt.subplots(figsize=(13,5))
daily_sorted = daily.sort_values('date')
ax1.plot(daily_sorted['date'], daily_sorted['daily_pnl'], color='#2E86C1', label='Daily Closed PnL')
ax1.set_ylabel('Daily Closed PnL (USD)', color='#2E86C1')
ax1.set_xlabel('Date')
ax2 = ax1.twinx()
ax2.plot(daily_sorted['date'], daily_sorted['sentiment_value'], color='#E67E22', alpha=0.6, label='Sentiment Index Value')
ax2.set_ylabel('Fear & Greed Index Value', color='#E67E22')
plt.title('Daily Trader PnL vs. Fear & Greed Index Over Time')
fig.tight_layout()
plt.savefig('/home/claude/charts/05_timeseries_pnl_sentiment.png')
plt.close()

# Chart 6: Accounts better in Fear vs Greed (pie)
fig, ax = plt.subplots(figsize=(6,6))
counts = acct_sent_pnl['better_in'].value_counts()
ax.pie(counts.values, labels=counts.index, autopct='%1.0f%%', colors=['#E74C3C','#2ECC71'])
ax.set_title('Share of Accounts More Profitable in Fear vs Greed')
plt.tight_layout()
plt.savefig('/home/claude/charts/06_accounts_fear_vs_greed.png')
plt.close()

# Chart 7: Correlation heatmap
fig, ax = plt.subplots(figsize=(6,5))
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, ax=ax, fmt='.2f')
ax.set_title('Correlation: Daily PnL, Volume, Trade Count, Sentiment Value')
plt.tight_layout()
plt.savefig('/home/claude/charts/07_correlation_heatmap.png')
plt.close()

# Chart 8: Avg trade size by sentiment (proxy for risk appetite)
fig, ax = plt.subplots(figsize=(8,5))
avg_size[['Open Long','Open Short']].reindex(order).plot(kind='bar', ax=ax, color=['#2ECC71','#E74C3C'])
ax.set_title('Average Trade Size (USD) by Sentiment & Direction')
ax.set_ylabel('Avg Size USD')
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig('/home/claude/charts/08_avg_size_by_sentiment.png')
plt.close()

print("\nAll charts saved.")

# Save summary tables for report use
summary = {
    'pnl_by_class': pnl_by_class,
    'winrate': winrate,
    'vol_by_class': vol_by_class,
    'ls_ct': ls_ct,
    'acct_pnl_top': acct_pnl.head(5),
    'acct_pnl_bottom': acct_pnl.tail(5),
    'coin_pnl_top': coin_pnl.head(5),
    'coin_pnl_bottom': coin_pnl.tail(5),
    'top_coins': top_coins,
    'corr': corr,
    'better_in_counts': acct_sent_pnl['better_in'].value_counts()
}
import pickle
with open('/home/claude/summary.pkl','wb') as f:
    pickle.dump(summary, f)
