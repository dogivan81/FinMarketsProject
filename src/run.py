"""Recover a risk-neutral distribution from external bid/ask CSV quotes."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from recovery import terminal_grid, recover_calls, gap_price
from bounds import gap_price_bounds


def load_quotes(path):
    with open(path, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    strikes = np.array([float(row['strike']) for row in rows])
    bid = np.array([float(row['bid']) for row in rows])
    ask = np.array([float(row['ask']) for row in rows])
    if not len(strikes) or (bid>ask).any() or (bid<0).any() or (strikes<=0).any():
        raise ValueError('Invalid quote data')
    return strikes,bid,ask


def experiment(spot,rate,maturity,strikes,bid,ask,pay,trigger,n=101,scale=1.):
    states=terminal_grid(spot,rate,maturity,strikes,trigger,n,scale)
    mids=(bid+ask)/2
    recovered=recover_calls(spot,rate,maturity,states,strikes,mids)
    error=recovered.fitted_prices-mids
    inside=np.logical_and(recovered.fitted_prices>=bid-1e-7,recovered.fitted_prices<=ask+1e-7)
    return states,recovered,{
        'n_states':n,'grid_scale':scale,'grid_max':float(states[-1]),
        'gap_price':gap_price(states,recovered.probabilities,rate,maturity,pay,trigger),
        'mean_absolute_call_error':float(np.mean(np.abs(error))),
        'max_absolute_call_error':float(np.max(np.abs(error))),
        'inside_bid_ask_share':float(np.mean(inside)),
        'probability_sum':float(np.sum(recovered.probabilities)),
        'discounted_mean':float(np.exp(-rate*maturity)*(states@recovered.probabilities)),
        'objective':float(recovered.objective),
    }


def load_config(path):
    config_path = Path(path).resolve()
    with config_path.open(encoding='utf-8') as file:
        config = json.load(file)
    required = {'quotes', 'spot', 'rate', 'maturity', 'pay_strike', 'trigger', 'out'}
    missing = required - config.keys()
    if missing:
        raise ValueError('Missing config parameters: ' + ', '.join(sorted(missing)))
    if not isinstance(config['quotes'], str) or not isinstance(config['out'], str):
        raise ValueError('Config paths must be strings')
    for key in ('spot', 'rate', 'maturity', 'pay_strike', 'trigger'):
        if not isinstance(config[key], (int, float)) or isinstance(config[key], bool) or not np.isfinite(config[key]):
            raise ValueError(f'Config parameter {key} must be a finite number')
    if config['spot'] <= 0 or config['maturity'] <= 0 or config['trigger'] <= 0 or config['pay_strike'] > config['trigger']:
        raise ValueError('Invalid financial parameters in config')
    bounds_indices = config.get('bounds_experiment_indices', [])
    if not isinstance(bounds_indices, list) or any(type(i) is not int or i < 0 for i in bounds_indices):
        raise ValueError('bounds_experiment_indices must be a list of nonnegative integers')
    experiments = config.get('experiments')
    if not isinstance(experiments, list) or not experiments:
        raise ValueError('Config experiments must be a nonempty list')
    for i, item in enumerate(experiments):
        if not isinstance(item, dict) or set(item) != {'n_states', 'grid_scale', 'trigger_offset'}:
            raise ValueError(f'Experiment {i} must have n_states, grid_scale and trigger_offset')
        n, scale, offset = item['n_states'], item['grid_scale'], item['trigger_offset']
        if type(n) is not int or n < 2:
            raise ValueError(f'Experiment {i}: n_states must be an integer >= 2')
        if (type(scale) not in (float, int) or not np.isfinite(scale) or scale <= 0):
            raise ValueError(f'Experiment {i}: grid_scale must be positive and finite')
        if (type(offset) not in (float, int) or not np.isfinite(offset)
                or config['trigger'] + offset <= 0
                or config['pay_strike'] > config['trigger'] + offset):
            raise ValueError(f'Experiment {i}: invalid trigger_offset')
    if any(i >= len(experiments) for i in bounds_indices) or len(set(bounds_indices)) != len(bounds_indices):
        raise ValueError('bounds_experiment_indices must contain distinct valid experiment indices')
    # Relative paths are resolved relative to the config file, not the working directory.
    config['quotes'] = str((config_path.parent / config['quotes']).resolve())
    config['out'] = str((config_path.parent / config['out']).resolve())
    return config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.json', help='Path to experiment config JSON')
    args = ap.parse_args()
    config = load_config(args.config)
    out = Path(config['out'])
    out.mkdir(parents=True,exist_ok=True)
    spot,rate,T=config['spot'],config['rate'],config['maturity']
    strikes, bid, ask = load_quotes(config['quotes'])
    label = ('synthetic_not_market_data'
             if Path(config['quotes']).name == 'synthetic_quotes.csv'
             else 'user_supplied_quotes')
    runs=[]
    base_states=None;base_result=None
    for idx, item in enumerate(config['experiments']):
        n = item['n_states']
        scale = item['grid_scale']
        trigger = config['trigger'] + item['trigger_offset']
        print(f'Running experiment {idx}: n_states={n}, grid_scale={scale}, trigger={trigger}', flush=True)
        states,res,metrics=experiment(spot,rate,T,strikes,bid,ask,config['pay_strike'],trigger,n,scale)
        if idx in config.get('bounds_experiment_indices', []):
            try:
                interval = gap_price_bounds(states, strikes, bid, ask, spot, rate, T,
                                            config['pay_strike'], trigger)
                metrics['gap_bid_ask_bounds'] = {
                    'feasible': True, 'lower': interval.lower, 'upper': interval.upper,
                    'width': interval.upper - interval.lower,
                    'lsq_price_inside_interval': bool(interval.lower - 1e-5 <= metrics['gap_price'] <= interval.upper + 1e-5),
                }
                with open(out / f'gap_bounds_probabilities_experiment_{idx}.csv', 'w', newline='') as bf:
                    bw = csv.writer(bf)
                    bw.writerow(['terminal_price', 'q_lower', 'q_upper'])
                    bw.writerows(zip(states, interval.lower_probabilities, interval.upper_probabilities))
            except ValueError as exc:
                metrics['gap_bid_ask_bounds'] = {'feasible': False, 'reason': str(exc)}
        # Save each run separately; keep legacy files for the first run below.
        with open(out / f'probabilities_experiment_{idx}.csv', 'w', newline='') as pf:
            writer = csv.writer(pf)
            writer.writerow(['terminal_price', 'risk_neutral_probability'])
            writer.writerows(zip(states, res.probabilities))
        with open(out / f'quote_fit_experiment_{idx}.csv', 'w', newline='') as qf:
            writer = csv.writer(qf)
            writer.writerow(['strike', 'bid', 'ask', 'mid', 'model', 'residual', 'inside_spread'])
            for strike, b, a, model in zip(strikes, bid, ask, res.fitted_prices):
                writer.writerow([strike, b, a, (b+a)/2, model,
                                 model-(b+a)/2, int(b-1e-7 <= model <= a+1e-7)])
        metrics['trigger']=trigger
        runs.append(metrics)
        if base_result is None:base_states,base_result=states,res
    with open(out/'summary.json','w') as f:
        json.dump({'data_type':label,'spot':spot,'rate':rate,'maturity':T,'pay_strike':config['pay_strike'],
                   'quoted_strikes':strikes.tolist(),'runs':runs},f,indent=2)
    with open(out/'probabilities.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['terminal_price','risk_neutral_probability'])
        w.writerows(zip(base_states,base_result.probabilities))
    with open(out/'quote_fit.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['strike','bid','ask','mid','model','residual','inside_spread'])
        for k,b,a,m in zip(strikes,bid,ask,base_result.fitted_prices):
            w.writerow([k,b,a,(b+a)/2,m,m-(b+a)/2,int(b-1e-7<=m<=a+1e-7)])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4))
    ax.bar(base_states,base_result.probabilities,width=base_states[1]-base_states[0])
    ax.set(xlabel='Terminal stock price',ylabel='Risk-neutral probability',title='Recovered terminal distribution')
    fig.tight_layout();fig.savefig(out/'distribution.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(strikes,(bid+ask)/2,'o',label='Quoted mid')
    ax.plot(strikes,base_result.fitted_prices,'x',label='Model')
    ax.set(xlabel='Strike',ylabel='Call price',title='Call price fit');ax.legend()
    fig.tight_layout();fig.savefig(out/'call_fit.png',dpi=170);plt.close(fig)
    print(json.dumps({'data_type':label,'runs':runs},indent=2))

if __name__=='__main__':main()
