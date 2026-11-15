"""Make reproducible figures and a concise Markdown report from saved experiment output.

Usage: python scripts/build_report.py --results results_market
No optimization is rerun; data are read from the existing experiment CSV/JSON.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def save_plot(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results_market')
    ap.add_argument('--experiment', type=int, default=None,
                    help='Primary experiment index; default: largest n_states with grid_scale=1 and baseline trigger')
    args = ap.parse_args()
    root = Path(args.results)
    summary_path = root / 'summary.json'
    if not summary_path.exists():
        ap.error(f'{summary_path} not found: run src/run.py first')
    data = json.loads(summary_path.read_text(encoding='utf-8'))
    runs = data['runs']
    base_trigger = runs[0]['trigger']
    choices = [(i, run) for i, run in enumerate(runs)
               if run['grid_scale'] == 1 and run['trigger'] == base_trigger]
    if not choices:
        raise ValueError('No baseline-grid experiments')
    selected_index = (args.experiment if args.experiment is not None
                      else max(choices, key=lambda pair: pair[1]['n_states'])[0])
    if not 0 <= selected_index < len(runs):
        raise ValueError('Invalid experiment index')
    chosen = runs[selected_index]
    prob_path = root / f'probabilities_experiment_{selected_index}.csv'
    fit_path = root / f'quote_fit_experiment_{selected_index}.csv'
    if not prob_path.exists() or not fit_path.exists():
        raise FileNotFoundError('Per-experiment CSV files are absent. Rerun src/run.py with the updated version.')
    prob_rows, fit_rows = read_csv(prob_path), read_csv(fit_path)
    states = np.array([float(r['terminal_price']) for r in prob_rows])
    qs = np.array([float(r['risk_neutral_probability']) for r in prob_rows])
    strikes = np.array([float(r['strike']) for r in fit_rows])
    bid = np.array([float(r['bid']) for r in fit_rows])
    ask = np.array([float(r['ask']) for r in fit_rows])
    mid = np.array([float(r['mid']) for r in fit_rows])
    model = np.array([float(r['model']) for r in fit_rows])
    pictures = root / 'report_figures'
    pictures.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(states, qs, width=(states[1] - states[0]) * .95)
    ax.axvline(data['spot'], color='black', linestyle=':', linewidth=1,
               label='Spot at observation date')
    ax.set(xlabel='Terminal index level', ylabel='Risk-neutral probability',
           title=f'Recovered discrete distribution ({chosen["n_states"]} states)')
    ax.legend()
    save_plot(fig, pictures / 'distribution_selected.png')

    order = np.argsort(strikes)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.fill_between(strikes[order], bid[order], ask[order], alpha=.25, label='Observed bid–ask range')
    ax.plot(strikes[order], mid[order], linewidth=1.5, label='Market midpoint')
    ax.plot(strikes[order], model[order], linestyle='--', linewidth=1.3, label='Fitted option price')
    ax.set(xlabel='Strike', ylabel='Call option price', title='Call option price fit')
    ax.legend()
    save_plot(fig, pictures / 'call_fit_selected.png')

    # A quote is within bid-ask iff bid - mid <= model - mid <= ask - mid.
    residuals = model - mid
    lower_deviation = bid - mid
    upper_deviation = ask - mid
    inside = (model >= bid - 1e-9) & (model <= ask + 1e-9)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.fill_between(
        strikes[order], lower_deviation[order], upper_deviation[order],
        color='tab:blue', alpha=0.18, label='Allowed bid-ask deviations',
    )
    ax.plot(strikes[order], lower_deviation[order],
            color='tab:blue', linewidth=0.8, alpha=0.6)
    ax.plot(strikes[order], upper_deviation[order],
            color='tab:blue', linewidth=0.8, alpha=0.6)
    ax.scatter(strikes[inside], residuals[inside], s=15,
               color='tab:orange', label='Model minus midpoint', zorder=3)
    if not np.all(inside):
        ax.scatter(strikes[~inside], residuals[~inside], s=32,
                   color='tab:red', marker='x',
                   label='Outside bid-ask', zorder=4)
    ax.axhline(0, linewidth=1, color='black', linestyle=':',
               label='Market midpoint')
    ax.set(xlabel='Strike', ylabel='Model price − market midpoint',
           title='Call price residuals and bid-ask tolerance')
    ax.legend(loc='best')
    save_plot(fig, pictures / 'residuals_selected.png')

    baseline_runs = sorted([r for _, r in choices], key=lambda r: r['n_states'])
    counts = [r['n_states'] for r in baseline_runs]
    vals = [r['gap_price'] for r in baseline_runs]
    fig, ax = plt.subplots(figsize=(9, 4.1))
    ax.plot(counts, vals, marker='o')
    ax.set(xlabel='Number of terminal states', ylabel='Gap option price',
           title='Grid resolution sensitivity')
    save_plot(fig, pictures / 'grid_sensitivity.png')

    bound = chosen.get('gap_bid_ask_bounds')
    if bound and bound['feasible']:
        fig, ax = plt.subplots(figsize=(8, 2.4))
        ax.plot([bound['lower'], bound['upper']], [0, 0], linewidth=5, alpha=.5)
        ax.scatter([bound['lower'], bound['upper']], [0, 0], s=55, label='Bid–ask feasible bounds')
        ax.scatter([chosen['gap_price']], [0], marker='D', s=60, label='Constrained LS estimate')
        ax.set(xlabel='Gap option value', yticks=[], title='Gap option price interval')
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.35), ncol=2)
        save_plot(fig, pictures / 'gap_bounds.png')

    lines = [
        '# Part I — Numerical results', '',
        f'Input: `{data["data_type"]}`. Quoted options: {len(strikes)}.',
        f'Spot: {data["spot"]:.2f}; continuous rate: {data["rate"]:.6%}; '
        f'maturity: {data["maturity"]:.8f} years.',
        f'Gap option: payout strike {data["pay_strike"]:.2f}, trigger {base_trigger:.2f}.', '',
        '**Model assumption:** dividends of the S&P 500 index are ignored. '
        'This is an approximation, not a property of the actual market.', '',
        '## Fit and sensitivity', '',
        '| States | Grid scale | Trigger | Gap price | Call MAE | In bid–ask |',
        '|---:|---:|---:|---:|---:|---:|',
    ]
    for r in runs:
        lines.append(f'| {r["n_states"]} | {r["grid_scale"]:.2f} | {r["trigger"]:.2f} | '
                     f'{r["gap_price"]:.4f} | {r["mean_absolute_call_error"]:.5f} | '
                     f'{100*r["inside_bid_ask_share"]:.2f}% |')
    lines += ['', f'## Selected experiment: {selected_index} ({chosen["n_states"]} states)', '',
              f'Gap option valuation: **{chosen["gap_price"]:.4f}** index points.',
              f'Mean absolute call price residual: **{chosen["mean_absolute_call_error"]:.5f}**.',
              f'Maximum absolute call price residual: **{chosen["max_absolute_call_error"]:.5f}**.',
              f'Call quotes inside bid–ask: **{100*chosen["inside_bid_ask_share"]:.2f}%**.',
              f'Probability sum: {chosen["probability_sum"]:.12f}; '
              f'discounted terminal expectation: {chosen["discounted_mean"]:.8f}.', '',
              '![Recovered distribution](report_figures/distribution_selected.png)', '',
              '![Fit](report_figures/call_fit_selected.png)', '',
              '![Residuals](report_figures/residuals_selected.png)', '',
              'The shaded region shows bid–ask deviations from the market midpoint; '
              'points outside it violate the spread.', '',
              '![Grid sensitivity](report_figures/grid_sensitivity.png)', '']
    if bound:
        lines.extend(['## Bid–ask-compatible price range', ''])
        if bound['feasible']:
            lines.extend([f'Lower: **{bound["lower"]:.4f}**, upper: **{bound["upper"]:.4f}**; '
                          f'width: **{bound["width"]:.4f}**.',
                          f'Chosen least-squares price inside interval: '
                          f'**{bound["lsq_price_inside_interval"]}**.', '',
                          '![Bounds](report_figures/gap_bounds.png)', ''])
        else:
            lines.extend([f'No feasible interval: {bound.get("reason", "unspecified")}', ''])
    lines += ['## Interpretation', '',
              'Increasing the number of grid states improves the observed call-quote fit '
              'in this dataset; differences in gap-option prices indicate sensitivity to '
              'the discretization and selection of a risk-neutral distribution.',
              'The bid–ask bounds describe alternative prices consistent with the stated '
              'finite-state constraints. They are not observed market quotes for the gap option.',
              'The reconstructed distribution is terminal only; it does not determine '
              'a dynamic hedge. The CRR-based hedging model is handled in Part II.', '',
              'Reproducibility: run `python src/run.py --config config_market.json` '
              'and then `python scripts/build_report.py --results results_market`.', '']
    (root / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'Wrote {root / "REPORT.md"} and charts under {pictures}')


if __name__ == '__main__':
    main()
