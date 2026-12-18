import pandas as pd
from result_helper import load_results

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
import math


colors = {        
        'genres':                'cyan',
        'genres+aspect':         'skyblue',  
        'genres+interpretation':     'royalblue',
        'genres+manifestation':  'blue',  

        'plot':                  'pink',  
        'plot+aspect':           'violet',
        'plot+interpretation':       'magenta',
        'plot+manifestation':    'mediumvioletred',

        'genres_plot':                              'honeydew',  
        'genres_plot+aspect':                       'darkseagreen',
        'genres_plot+interpretation':                   'lime',  
        'genres_plot+manifestation':                'olive', 
        'genres_plot+aspect_interpretation_manifestation': 'darkgreen', 
}


label_map = {
    'genres':          'G',
    'plot':            'P',
    'genres_plot':     'GP',
    'genres+aspect':             'GA',
    'genres+interpretation':         'GI',
    'genres+manifestation':      'GM',
    'plot+aspect':               'PA',
    'plot+interpretation':           'PI',
    'plot+manifestation':        'PM',
    'genres_plot+aspect':                        'GPA',
    'genres_plot+interpretation':                    'GPI',
    'genres_plot+manifestation':                 'GPM',
    'genres_plot+aspect_interpretation_manifestation':'GPAIM',
}

metrics_to_use = {    
    'precision': {'name': 'Precision', 'd': 4, 'scale': 1},
    'recall':    {'name': 'Recall', 'd': 4, 'scale': 1},    
    'ndcg':      {'name': 'nDCG', 'd': 4, 'scale': 1},
    'hit':       {'name': 'HitRate',  'd': 4, 'scale': 1},
    'epc':       {'name': 'EPC', 'd': 4, 'scale': 1},
    'gini':      {'name': '1-Gini','d': 4, 'scale': 1},
}


def plot_francobollo(K, metrics, models, save_fig=None):
    if len(models) > 3:
        _hspace = 0.45
        _top=0.825
        _cell_pos_top_k = 0.017    
        _cell_pos_rect = 0.02
        pad_h_model = 0.025
    else:
        _hspace = 0.4
        _top=0.8
        _cell_pos_top_k = 0.021
        _cell_pos_rect = 0.025
        pad_h_model = 0.035

    n_cols = 2
    n_rows = int(np.ceil((len(models)*2) / n_cols))

    
    pad = 0.03  # padding around each outer box (in figure fraction)
    pad_h = 0.01  # padding around each outer box (in figure fraction)
    # pad_h_model = 0.035 #0.035

    fig = plt.figure(figsize=(12 * n_cols, 7 * n_rows))  

    outer_grid = gridspec.GridSpec(
        n_rows, n_cols, figure=fig,
        hspace=_hspace, wspace=0.15,
        left=0.04, right=0.96, bottom=0.05, top=_top,
    )

    all_handles, all_labels = [], []

    models_dataset_dict = {
        'ML1M': 'ML1M',
        'DBBOOK': 'DBbook',
    }

    models_dataset = [f"{model} - {models_dataset_dict[dataset]}" for model in models for dataset in ['ML1M', 'DBBOOK']]

    for model_idx, model in enumerate(models_dataset):
        row, col = divmod(model_idx, n_cols)

        inner_grid = gridspec.GridSpecFromSubplotSpec(
            1, len(metrics),
            subplot_spec=outer_grid[row, col],
            wspace=1 
        )

        model_name = model.split(' - ')[0]
        dataset = model.split(' - ')[1]

        df_avg, df_b = load_results(model=model_name, group='all_hp', K=[K], dataset=dataset)
        df_avg = df_avg.merge(df_b, left_on='config', right_on='config', how='inner')
        configs = df_avg['config'].tolist()

        for metric_idx, metric_key in enumerate(metrics.keys()):
            metric = f"{metric_key}@{K}"
            ax = fig.add_subplot(inner_grid[0, metric_idx])

            values_dict = {
                'genres_plot': set(),
                'plot': set(),
                'genres': set(),
            }

            for config_idx, config in enumerate(configs):
                value = df_avg[df_avg['config'] == config][metric].values[0]

                if 'genres_plot' in config:
                    scatter_x = 1.25
                    # marker='s'
                elif 'genres' in config:
                    scatter_x = 0.25
                    # marker='o'
                elif 'plot' in config:
                    scatter_x = 0.75
                    # marker='D'

                if 'aspect' in config:
                    marker='s'
                elif 'interpretation' in config:
                    marker='o'
                elif 'manifestation' in config:
                    marker='D'
                else:
                    marker='P'
                if 'aspect_interpretation_manifestation' in config:
                    marker='>'



                marker_size = 100 if marker == 'D' or marker == 's' else 150
                ax.scatter(
                    [scatter_x], [value],
                    marker=marker,
                    s=marker_size,
                    label=config,
                    #color=colors[config_idx % len(colors)],
                    color=colors[config],
                    edgecolors='black',
                    linewidths=1,
                    alpha=0.8
                )            

            best_value = df_avg[metric].max()

            ax.set_title(metrics[metric.split('@')[0]]['name'], fontsize=16, pad=12, fontweight='bold')
            ax.set_xticks([])
            ax.grid(True, alpha=0.4, linestyle='--')
            ax.yaxis.set_major_locator(plt.MaxNLocator(8))  
            #ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.4f}'))
            decimals = metrics[metric.split('@')[0]]['d']
            scale    = metrics[metric.split('@')[0]]['scale']

            ax.yaxis.set_major_formatter(plt.FuncFormatter(
                lambda x, p, d=decimals, s=scale: f'{x*s:.{d}f}'
            ))

            ax.tick_params(axis='y', labelsize=13)
            
            ax.set_xlim(0, 1.5)
            ax.axvline(x=0.5, color='gray', linewidth=0.8, linestyle='-', alpha=0.6)
            ax.axvline(x=1, color='gray', linewidth=0.8, linestyle='-', alpha=0.6)

            if model_idx == 0 and metric_idx == 0:
                all_handles, all_labels = ax.get_legend_handles_labels()

        # Draw a border box around the outer cell with padding
        cell_pos = outer_grid[row, col].get_position(fig)

        rect = mpatches.FancyBboxPatch(
            (cell_pos.x0 - 0.035, cell_pos.y0 - pad_h),
            cell_pos.width + 0.045,
            cell_pos.height + 2 * _cell_pos_rect,
            boxstyle="round,pad=0",
            linewidth=1,
            edgecolor='gray',
            facecolor='whitesmoke',
            transform=fig.transFigure,
            zorder=0,
            clip_on=False,
        )
        fig.add_artist(rect)

        fig.text(
            cell_pos.x0 + (cell_pos.width / 2),
            cell_pos.y1 + _cell_pos_top_k,
            f'Top@{K}',
            fontsize=15,
            ha='center', va='bottom',
            transform=fig.transFigure,
            color='black',
            #fontstyle='italic'
        )
        

        # Model title above each outer cell        
        fig.text(
            cell_pos.x0 + (cell_pos.width / 2),
            cell_pos.y1 + pad_h_model + 0.01,
            model,
            fontsize=18, fontweight='bold',
            transform=fig.transFigure,
            ha='center', va='bottom'
        )

    # Hide unused outer cells
    for idx in range(len(models), n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        fig.add_subplot(outer_grid[row, col]).axis('off')


    dummy_handle = mpatches.Patch(visible=False, label='')

    row1 = ['genres',      'genres+aspect',      'genres+interpretation',    'genres+manifestation', '']
    row2 = ['plot',        'plot+aspect',         'plot+interpretation',      'plot+manifestation',   '']
    row3 = ['genres_plot', 'genres_plot+aspect',  'genres_plot+interpretation','genres_plot+manifestation', 'genres_plot+aspect_interpretation_manifestation']

    label_to_handle = dict(zip(all_labels, all_handles))

    # Matplotlib fills legends column-by-column, so we must reorder to col-major
    # to get the visual row-major layout we want
    n_rows_leg, n_cols_leg = 3, 5
    rows = [row1, row2, row3]

    col_major_handles, col_major_labels = [], []
    for col in range(n_cols_leg):
        for row in rows:
            lbl = row[col]
            if lbl == '':
                col_major_handles.append(dummy_handle)
                col_major_labels.append('')
            elif lbl in label_to_handle:
                col_major_handles.append(label_to_handle[lbl])
                # col_major_labels.append(lbl)
                col_major_labels.append(label_map.get(lbl, lbl))

    fig.legend(col_major_handles, col_major_labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.94),
        ncol=5, fontsize=18, framealpha=0.9
    )

    if save_fig:
        plt.savefig(f"plot_{save_fig}.svg")
        plt.savefig(f"plot_{save_fig}.pdf")
    plt.show()


if __name__ == "__main__":    

    K = [10, 20]
    for k in K:
        models_1 = ['VBPR', 'MMGCN', 'SLMRec', 'LATTICE']
        plot_francobollo(K=k, metrics=metrics_to_use, models=models_1, save_fig=f'models_group1_top{k}')
        models_2 = ['FREEDOM', 'SMORE', 'DRAGON', 'PGL', 'MSCA'] 
        plot_francobollo(K=k, metrics=metrics_to_use, models=models_2, save_fig=f'models_group2_top{k}')