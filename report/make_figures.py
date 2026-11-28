"""Publication figures from saved evidence; vector PDFs plus PNG previews."""
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.mpl-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'report'
FIG = HERE / 'figures'
TABLE = HERE / 'tables'
sys.path.insert(0, str(ROOT / 'analysis' if (ROOT / 'analysis').is_dir() else HERE / 'analysis_snapshot'))
from compare_course_models import GaussianDiscriminant

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                     'axes.titlesize': 9, 'axes.labelsize': 8,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 7, 'pdf.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .6, 'grid.linewidth': .4,
                     'grid.alpha': .25, 'savefig.facecolor': 'white'})
CLASSES = ['BRCA', 'COAD', 'KIRC', 'LUAD', 'PRAD']
COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00']
MODEL_NAMES = ['PCA + LDA', 'Regularized LDA', 'PCA + QDA', 'PCA + reg. QDA',
               'kNN', 'PCA + KDE', 'Single tree', 'Bagged trees', 'Random forest']
FIGURE_DATA = {}
MANIFEST = []


def read(path):
    target = ROOT / path
    if not target.exists():
        if path.startswith('analysis/'):
            target = HERE / 'analysis_snapshot' / path[len('analysis/'):]
        elif path.startswith('report/'):
            target = HERE / path[len('report/'):]
    return json.loads(target.read_text())


def save(fig, stem, data, sources, kind='measured'):
    fig.savefig(FIG / (stem + '.pdf'), bbox_inches='tight', pad_inches=.04)
    fig.savefig(FIG / (stem + '.png'), dpi=180, bbox_inches='tight', pad_inches=.04)
    plt.close(fig)
    FIGURE_DATA[stem] = data
    MANIFEST.append({'stem': stem, 'kind': kind, 'sources': sources,
                     'pdf': 'figures/' + stem + '.pdf', 'preview': 'figures/' + stem + '.png'})


def main():
    FIG.mkdir(exist_ok=True)
    TABLE.mkdir(exist_ok=True)
    facts = read('report/evidence/facts.json')
    diagnostics = read('report/evidence/diagnostics.json')
    result = read('analysis/course_comparison/results.json')
    selection = read('analysis/course_comparison/selection.json')
    controls = read('analysis/robustness/controls.json')
    e = np.load(HERE / 'evidence/exploration.npz')
    rows = result['results'][:-1]
    cv = {c['spec']['id']: c for c in selection['candidates']}
    source_result = ['analysis/course_comparison/results.json', 'analysis/course_comparison/selection.json']

    # Dataset composition.
    fig, ax = plt.subplots(figsize=(3.42, 2.25), layout='constrained')
    train = np.array([facts['train_counts'][c] for c in CLASSES])
    test = np.array([facts['test_counts'][c] for c in CLASSES])
    x = np.arange(5)
    ax.bar(x, train, color=COLORS, width=.65)
    ax.bar(x, test, bottom=train, color=COLORS, alpha=.35, edgecolor='white', width=.65, hatch='//')
    for i, n in enumerate(train + test):
        ax.text(i, n + 5, str(n), ha='center', fontsize=8)
    ax.set(xticks=x, xticklabels=CLASSES, ylabel='Samples', ylim=(0, 345))
    ax.text(.98, .97, 'Solid: training\nHatched: test', transform=ax.transAxes, ha='right', va='top', fontsize=7)
    save(fig, 'class_distribution', {'classes': CLASSES, 'train': train.tolist(), 'test': test.tolist()}, ['report/evidence/facts.json'])

    # Training data distributions.
    fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.35), layout='constrained')
    edges, count = e['histogram_edges'], e['histogram_counts']
    axes[0].stairs(count / count.sum(), edges, fill=True, color='#0072B2', alpha=.75)
    axes[0].set(xlabel='Supplied expression value', ylabel='Fraction per histogram bin', title='(a) Training expression distribution')
    positive = e['variance'][e['variance'] > 1e-20]
    axes[1].hist(np.log10(positive), bins=55, color='#009E73', alpha=.8)
    axes[1].set(xlabel='log10(training gene variance)', ylabel='Genes', title='(b) Nonconstant gene variability')
    axes[1].text(.03, .95, '277 constant genes removed', transform=axes[1].transAxes, va='top', fontsize=7)
    save(fig, 'expression_distribution', {'counts': count.tolist(), 'edges': edges.tolist(),
        'log10_positive_variance': np.log10(positive).tolist()}, ['report/evidence/exploration.npz', 'report/evidence/facts.json'])

    # Principal components: no evaluation observations used to fit or draw the plot.
    fig, axes = plt.subplots(1, 2, figsize=(7.08, 2.7), layout='constrained')
    score, labels, ratio = e['scores'], e['labels'], e['pca_variance']
    for ax, (a, b), title in zip(axes, [(0, 1), (1, 2)], ['(a) First two components', '(b) Second and third components']):
        for c, color in zip(CLASSES, COLORS):
            idx = labels == c
            ax.scatter(score[idx, a], score[idx, b], s=9, alpha=.7, color=color, label=c, linewidths=0)
        ax.set(xlabel=f'PC{a+1} ({100*ratio[a]:.1f}%)', ylabel=f'PC{b+1} ({100*ratio[b]:.1f}%)', title=title)
    axes[1].legend(loc='best', markerscale=1.5, frameon=False, ncol=1)
    save(fig, 'pca_projection', {'sample_ids': e['sample_ids'].tolist(), 'scores': score.tolist(),
        'labels': labels.tolist(), 'variance_ratio': ratio[:3].tolist()}, ['report/evidence/exploration.npz'])

    fig, ax = plt.subplots(figsize=(3.42, 2.2), layout='constrained')
    cumulative = 100 * ratio.cumsum()
    ax.plot(np.arange(1, 101), cumulative, color='#0072B2', lw=1.4)
    for d in [10, 20, 100]:
        ax.scatter(d, cumulative[d-1], s=15, color='#D55E00', zorder=4)
        ax.annotate(f'{d}: {cumulative[d-1]:.1f}%', (d, cumulative[d-1]),
                    xytext=(-50 if d == 100 else 7, -12 if d == 10 else 7), textcoords='offset points', fontsize=7)
    ax.set(xlabel='Number of principal components', ylabel='Cumulative explained variance (%)', ylim=(0, 85), xlim=(0, 105))
    ax.grid(axis='y')
    save(fig, 'pca_variance', {'cumulative_percent': cumulative.tolist()}, ['report/evidence/exploration.npz'])

    fig, ax = plt.subplots(figsize=(7.08, 1.95), layout='constrained')
    im = ax.imshow(e['class_gene_means'], aspect='auto', cmap='RdBu_r', vmin=-2, vmax=2)
    ax.set(yticks=np.arange(5), yticklabels=CLASSES, xticks=np.arange(40),
           xticklabels=[str(g).replace('gene_', 'g') for g in e['top_gene_names']])
    ax.tick_params(axis='x', labelrotation=90, labelsize=6)
    ax.set_xlabel('40 genes selected by training variance; labels are anonymous identifiers')
    fig.colorbar(im, ax=ax, shrink=.9, pad=.015, label='Class mean (training z-score)')
    save(fig, 'class_expression_heatmap', {'genes': e['top_gene_names'].tolist(),
        'class_means_z': e['class_gene_means'].tolist()}, ['report/evidence/exploration.npz'])

    # Transparent procedure illustration, generated in vector form.
    fig, ax = plt.subplots(figsize=(7.08, 2.3))
    ax.set(xlim=(0, 10), ylim=(0, 3)); ax.axis('off')
    def box(x, y, w, h, text, color='#e8f1f7'):
        patch = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=.04', facecolor=color, edgecolor='#426175', linewidth=.7)
        ax.add_patch(patch); ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=8)
    def arrow(a, b):
        ax.annotate('', b, a, arrowprops={'arrowstyle': '-|>', 'lw': .9, 'color': '#426175'})
    box(.1, 1.1, 1.45, .8, '801 samples\n20,531 genes')
    box(2.1, 1.65, 1.65, .8, '640 training\nStratified split')
    box(2.1, .15, 1.65, .8, '161 test\nPreviously exposed', '#f7eee8')
    box(4.35, 1.65, 2.0, .8, '5 training folds\nFit preprocessing\ninside each fold')
    box(6.95, 1.65, 2.6, .8, 'Compare fixed grids\nSelect by CV macro-F1\nFreeze one per family')
    box(6.95, .15, 2.6, .8, 'Refit on all training data\nEvaluate saved test split\nSave every prediction', '#e9f3eb')
    arrow((1.55, 1.65), (2.1, 2.05)); arrow((1.55, 1.35), (2.1, .55))
    arrow((3.75, 2.05), (4.35, 2.05)); arrow((6.35, 2.05), (6.95, 2.05))
    arrow((8.25, 1.65), (8.25, .95)); arrow((3.75, .55), (6.95, .55))
    save(fig, 'evaluation_workflow', {'training': 640, 'test': 161, 'cv_folds': 5}, source_result, 'schematic')

    # Synthetic explanation of statistical assumptions, clearly separate from data.
    rng = np.random.default_rng(883)
    toy = np.vstack([rng.multivariate_normal(m, c, 35) for m, c in [
        ([-1.9, -.8], [[.8, .4], [.4, .5]]), ([1.4, -.6], [[.4, -.25], [-.25, 1.0]]),
        ([0, 1.8], [[.9, .1], [.1, .2]])]])
    ty = np.repeat(np.arange(3), 35)
    xx, yy = np.meshgrid(np.linspace(-4.5, 4.5, 180), np.linspace(-3.5, 4.0, 180))
    query = np.column_stack([xx.ravel(), yy.ravel()])
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.4), layout='constrained')
    for ax, pooled, lam, title in zip(axes, [True, False, False], [0, 0, 1],
                                    ['Shared covariance: LDA', 'Class covariance: QDA', 'Covariance + I: reg. QDA']):
        model = GaussianDiscriminant(pooled, lam).fit(toy, ty)
        decision = model.predict(query).reshape(xx.shape)
        ax.contourf(xx, yy, decision, levels=[-.5, .5, 1.5, 2.5], colors=COLORS[:3], alpha=.13)
        ax.contour(xx, yy, decision, levels=[.5, 1.5], colors='#555555', linewidths=.6)
        for c in range(3):
            ax.scatter(toy[ty == c, 0], toy[ty == c, 1], s=8, color=COLORS[c], alpha=.7)
        ax.set(title=title, xlabel='Synthetic feature 1', ylabel='Synthetic feature 2', xticks=[], yticks=[])
    save(fig, 'gaussian_geometry', {'synthetic_seed': 883, 'n_per_class': 35}, [], 'synthetic explanation')

    # Actual learning curves, same validation folds and fixed selected parameters.
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.7), layout='constrained', sharey=True)
    learning_data = {}
    for ax, family, color in zip(axes, ['Regularized LDA', 'kNN (k=3)', 'Random forest'], [COLORS[0], COLORS[4], COLORS[2]]):
        data = []
        for fraction in diagnostics['fractions']:
            records = [r for r in diagnostics['records'] if r['family'] == family and r['fraction'] == fraction]
            data.append({'n': records[0]['n_fit'], 'training_mean': float(np.mean([r['training_accuracy'] for r in records])),
                         'validation_mean': float(np.mean([r['validation_accuracy'] for r in records])),
                         'validation_sd': float(np.std([r['validation_accuracy'] for r in records], ddof=1))})
        learning_data[family] = data
        n = np.array([r['n'] for r in data])
        train_mean = 100*np.array([r['training_mean'] for r in data])
        val_mean = 100*np.array([r['validation_mean'] for r in data])
        sd = 100*np.array([r['validation_sd'] for r in data])
        ax.plot(n, train_mean, '--', color='#555555', lw=1, label='Training')
        ax.plot(n, val_mean, 'o-', color=color, markersize=3, lw=1.3, label='Validation')
        ax.fill_between(n, val_mean-sd, np.minimum(100, val_mean+sd), color=color, alpha=.14)
        ax.set(title=family, xlabel='Fitting samples', ylim=(94, 100.5), xticks=[51, 204, 512])
        ax.grid(axis='y')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].legend(frameon=False, loc='lower right')
    save(fig, 'learning_curves', learning_data, ['report/evidence/diagnostics.json'])

    fig, ax = plt.subplots(figsize=(3.42, 2.25), layout='constrained')
    prefix = []
    for b in [1, 5, 10, 25, 50, 100, 200, 300]:
        values = [r['accuracy'] for r in diagnostics['forest_prefix_curves'] if r['n_trees'] == b]
        prefix.append({'trees': b, 'mean': float(np.mean(values)), 'sd': float(np.std(values, ddof=1))})
    x = np.array([r['trees'] for r in prefix]); mean = 100*np.array([r['mean'] for r in prefix]); sd = 100*np.array([r['sd'] for r in prefix])
    ax.plot(x, mean, 'o-', color=COLORS[2], markersize=3, lw=1.2)
    ax.fill_between(x, mean-sd, np.minimum(100, mean+sd), color=COLORS[2], alpha=.15)
    ax.set(xscale='log', xlabel='Trees in fixed fitted forest (log scale)', ylabel='Validation accuracy (%)', ylim=(88, 100.5))
    ax.grid(axis='y')
    save(fig, 'forest_growth', prefix, ['report/evidence/diagnostics.json'])

    # Sensitivity surfaces use only original training CV.
    fig, axes = plt.subplots(2, 2, figsize=(7.08, 4.25), layout='constrained')
    sensitivity = {}
    for family in ['PCA + ordinary LDA', 'Regularized LDA', 'k-nearest neighbors', 'Kernel density classifier']:
        sensitivity[family] = [{'representation': c['spec']['representation'], 'params': c['spec']['params'],
                                'macro_f1': c['mean_macro_f1']} for c in selection['candidates'] if c['spec']['family'] == family]
    a = sensitivity['PCA + ordinary LDA']
    axes[0,0].plot([int(r['representation'][3:]) for r in a], [r['macro_f1'] for r in a], 'o-', color=COLORS[0], markersize=3)
    axes[0,0].set(title='(a) Ordinary LDA after PCA', xlabel='PCA components', ylabel='CV macro-F1')
    a = sensitivity['Regularized LDA']
    axes[0,1].plot([r['params']['lam'] for r in a], [r['macro_f1'] for r in a], 'o-', color=COLORS[0], markersize=3)
    axes[0,1].set(title='(b) Regularized LDA', xlabel='Lambda (log scale)', ylabel='CV macro-F1', xscale='log', ylim=(.97, 1.001))
    for rep, color in zip(['scaled_genes', 'pca20', 'pca50', 'pca100'], COLORS):
        a = [r for r in sensitivity['k-nearest neighbors'] if r['representation'] == rep]
        axes[1,0].plot([r['params']['n_neighbors'] for r in a], [r['macro_f1'] for r in a], 'o-', color=color, markersize=2, label='All genes' if rep=='scaled_genes' else rep.upper())
    axes[1,0].set(title='(c) k-nearest neighbors', xlabel='k', ylabel='CV macro-F1')
    axes[1,0].legend(frameon=False, ncol=2, fontsize=6)
    for rep, color in zip(['pca5', 'pca10', 'pca20'], COLORS):
        a = [r for r in sensitivity['Kernel density classifier'] if r['representation'] == rep]
        axes[1,1].plot([r['params']['bandwidth'] for r in a], [r['macro_f1'] for r in a], 'o-', color=color, markersize=2, label=rep.upper())
    axes[1,1].set(title='(d) Gaussian kernel density classifier', xlabel='Bandwidth (log scale)', ylabel='CV macro-F1', xscale='log')
    axes[1,1].legend(frameon=False, fontsize=6)
    for ax in axes.flat: ax.grid(axis='y')
    save(fig, 'cv_sensitivity', sensitivity, ['analysis/course_comparison/selection.json'])

    fig, axes = plt.subplots(1, 2, figsize=(7.08, 3.35), layout='constrained', sharey=True)
    yposition = np.arange(9)
    measured = facts['results'][:-1]
    accuracy = 100*np.array([r['test_accuracy'] for r in measured])
    low = 100*np.array([r['interval95'][0] for r in measured]); high = 100*np.array([r['interval95'][1] for r in measured])
    axes[0].errorbar(accuracy, yposition, xerr=[accuracy-low, high-accuracy], fmt='o', color=COLORS[0], markersize=4, capsize=2, elinewidth=1)
    axes[0].set(yticks=yposition, yticklabels=MODEL_NAMES, xlim=(92.5, 100.6), xlabel='Test accuracy (%)', title='(a) Accuracy with exact 95% intervals')
    axes[0].invert_yaxis(); axes[0].grid(axis='x')
    axes[1].scatter([r['test_macro_f1'] for r in measured], yposition, marker='s', color=COLORS[2], s=21, label='Test')
    axes[1].scatter([r['cv_macro_f1'] for r in measured], yposition, marker='x', color='#555555', s=23, label='Training CV')
    axes[1].set(xlim=(.96, 1.003), xlabel='Macro-F1', title='(b) Training-CV and test macro-F1')
    axes[1].legend(frameon=False, loc='lower left'); axes[1].grid(axis='x')
    save(fig, 'model_comparison', measured, ['report/evidence/facts.json'])

    fig, axes = plt.subplots(3, 3, figsize=(7.08, 5.9), layout='constrained')
    for ax, r, name in zip(axes.flat, rows, MODEL_NAMES):
        cm = np.asarray(r['confusion_matrix'])
        ax.imshow(cm, cmap='Blues', vmin=0, vmax=60)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, str(cm[i,j]), ha='center', va='center', fontsize=6.5, color='white' if cm[i,j] > 30 else '#222222')
        ax.set(xticks=np.arange(5), yticks=np.arange(5), xticklabels=CLASSES, yticklabels=CLASSES, title=name)
        ax.tick_params(axis='x', rotation=45, labelsize=6)
        ax.tick_params(axis='y', labelsize=6)
    save(fig, 'confusion_matrices', [{'model': r['spec']['family'], 'matrix': r['confusion_matrix']} for r in rows], ['analysis/course_comparison/results.json'])

    error_ids = sorted({p['sample_id'] for r in rows for p in r['mistakes']}, key=lambda s:int(s.split('_')[1]))
    matrix = np.array([[int(any(p['sample_id'] == sid for p in r['mistakes'])) for sid in error_ids] for r in rows])
    actual = {p['sample_id']:p['actual'] for r in rows for p in r['mistakes']}
    fig, ax = plt.subplots(figsize=(7.08, 2.75), layout='constrained')
    ax.imshow(matrix, cmap=ListedColormap(['#f2f4f5', '#D55E00']), vmin=0, vmax=1, aspect='auto')
    ax.set(yticks=np.arange(9), yticklabels=MODEL_NAMES, xticks=np.arange(len(error_ids)),
           xticklabels=[sid.replace('sample_', '')+'\n'+actual[sid] for sid in error_ids], xlabel='Test sample suffix and actual class; orange = incorrect')
    for i in range(9):
        for j in range(len(error_ids)):
            if matrix[i,j]: ax.text(j, i, 'x', ha='center', va='center', color='white', fontsize=8)
    save(fig, 'error_overlap', {'sample_ids': error_ids, 'actual': actual, 'matrix': matrix.tolist()}, ['analysis/course_comparison/results.json'])

    # Historical controls use the explicitly documented sklearn probability-average forest.
    fig, ax = plt.subplots(figsize=(3.42, 2.5), layout='constrained')
    control_data = {}
    for j, (name, display, color) in enumerate([('regularized_lda_all_lambda0.1', 'Reg. LDA', COLORS[0]), ('random_forest_leaf1', 'RF (historical)', COLORS[2])]):
        values = np.array([r['accuracy'] for r in controls['shuffled_training_label_controls'] if r['name'] == name]) * 100
        truth = next(r['accuracy'] for r in controls['true_label_control'] if r['name'] == name)*100
        ax.scatter(j + np.linspace(-.12,.12,5), values, color=color, s=20, label='Shuffled labels' if j==0 else None)
        ax.scatter(j, truth, marker='*', color=color, s=85, edgecolor='black', linewidth=.5, label='True labels' if j==0 else None)
        ax.plot([j-.2,j+.2], [values.mean(),values.mean()], color='black', lw=1)
        control_data[name] = {'shuffled_percent': values.tolist(), 'true_percent': truth}
    ax.axhline(37.5, color='#777777', ls='--', lw=.7, label='Majority baseline')
    ax.set(xticks=[0,1], xticklabels=['Reg. LDA','RF (historical)'], ylim=(0,107), ylabel='Validation accuracy (%)')
    ax.legend(frameon=False, fontsize=6, loc='center right')
    save(fig, 'label_shuffle_controls', control_data, ['analysis/robustness/controls.json'])

    fig, ax = plt.subplots(figsize=(3.42, 2.3), layout='constrained')
    repeated = {}
    for name, display, color in [('regularized_lda_all_lambda0.1','Reg. LDA',COLORS[0]), ('random_forest_leaf1','RF (historical)',COLORS[2])]:
        data = [r for r in controls['course_model_repeated_validation'] if r['name'] == name]
        values = np.array([r['accuracy'] for r in data])*100
        ax.plot(np.arange(1,11), values, 'o-', ms=3, lw=.8, label=display, color=color)
        repeated[name] = values.tolist()
    ax.set(xlabel='Training-only validation split', ylabel='Accuracy (%)', ylim=(97.5,100.25), xticks=[1,3,5,7,10])
    ax.legend(frameon=False, fontsize=7, loc='lower right'); ax.grid(axis='y')
    save(fig, 'repeated_validation', repeated, ['analysis/robustness/controls.json'])

    fig, ax = plt.subplots(figsize=(3.42, 2.8), layout='constrained')
    timing = [r['fit_seconds'] for r in rows]
    ax.barh(np.arange(9), timing, color=COLORS[0], height=.6)
    ax.set(yticks=np.arange(9), yticklabels=MODEL_NAMES, xscale='log', xlabel='Final estimator fit seconds (log scale)')
    ax.invert_yaxis(); ax.grid(axis='x')
    save(fig, 'runtime', {'models':MODEL_NAMES, 'seconds':timing}, ['analysis/course_comparison/results.json'])

    fig, ax = plt.subplots(figsize=(3.42, 2.75), layout='constrained')
    fold_accuracy = np.array([[100*f['accuracy'] for f in cv[r['spec']['id']]['folds']] for r in rows])
    ax.imshow(fold_accuracy, aspect='auto', cmap='Blues', vmin=95, vmax=100)
    for i in range(9):
        for j in range(5):
            ax.text(j,i,f'{fold_accuracy[i,j]:.1f}',ha='center',va='center',fontsize=6,color='white' if fold_accuracy[i,j]>98 else 'black')
    ax.set(yticks=np.arange(9), yticklabels=MODEL_NAMES, xticks=np.arange(5), xticklabels=['1','2','3','4','5'], xlabel='Training CV fold; cells show accuracy (%)')
    save(fig, 'fold_scores', {'models':MODEL_NAMES,'accuracy_percent':fold_accuracy.tolist()}, ['analysis/course_comparison/selection.json'])

    # Tables generated from evidence so manuscript values cannot drift manually.
    names = ['PCA + ordinary LDA', 'Regularized LDA', 'PCA + QDA', 'PCA + reg. QDA',
             '$k$NN', 'PCA + kernel density', 'Classification tree', 'Bagged trees', 'Random forest', 'Majority baseline']
    table = [r'\begin{tabular}{lrrrr}', r'\hline', r'Model & CV acc. (\%) & Test correct & Test acc. (\%) & Macro-F1 \\', r'\hline']
    for name, f in zip(names, facts['results']):
        table.append(f"{name} & {100*f['cv_accuracy']:.2f} & {f['correct']}/161 & {100*f['test_accuracy']:.2f} & {f['test_macro_f1']:.4f} \\\\")
    table += [r'\hline', r'\end{tabular}']
    (TABLE / 'results.tex').write_text('\n'.join(table)+'\n')
    table = [r'\begin{tabular}{lrrr}',r'\hline',r'Class & All & Training & Test \\',r'\hline']
    for c in CLASSES:
        table.append(f"{c} & {facts['class_counts'][c]} & {facts['train_counts'][c]} & {facts['test_counts'][c]} \\\\")
    table += [r'\hline',r'Total & 801 & 640 & 161 \\',r'\hline',r'\end{tabular}']
    (TABLE / 'classes.tex').write_text('\n'.join(table)+'\n')
    table = [r'\begin{tabular}{lrrrrr}',r'\hline',r'Model & BRCA & COAD & KIRC & LUAD & PRAD \\',r'\hline']
    for name,r in zip(names, result['results']):
        values = ' & '.join(f"{100*r['per_class'][c]['recall']:.2f}" for c in CLASSES)
        table.append(f'{name} & {values} \\\\')
    table += [r'\hline',r'\end{tabular}']
    (TABLE / 'recall.tex').write_text('\n'.join(table)+'\n')
    numbers = {'DataSamples':facts['n_samples'], 'GeneFeatures':facts['n_features'],
               'RetainedGenes':facts['genes_retained_training'], 'ConstantTrainingGenes':facts['constant_genes_training'],
               'ZeroFraction':f"{100*facts['training_zero_fraction']:.2f}",
               'PcaTwoVariance':f"{100*facts['pca_variance_cumulative']['2']:.2f}",
               'PcaTenVariance':f"{100*facts['pca_variance_cumulative']['10']:.2f}",
               'PcaTwentyVariance':f"{100*facts['pca_variance_cumulative']['20']:.2f}",
               'PcaHundredVariance':f"{100*facts['pca_variance_cumulative']['100']:.2f}",
               'PerfectLowerBound':f"{100*facts['results'][1]['interval95'][0]:.2f}"}
    (HERE / 'numbers.tex').write_text('\n'.join('\\newcommand{\\'+key+'}{'+str(value)+'}' for key,value in numbers.items())+'\n')
    (HERE / 'evidence/figure_data.json').write_text(json.dumps(FIGURE_DATA,indent=2)+'\n')
    MANIFEST.append({'stem':'tissue_expression_concept','kind':'AI-generated conceptual illustration',
                     'png':'figures/tissue_expression_concept.png','prompt':'artwork_prompt.txt',
                     'tool':'built-in image_gen','not_experimental_data':True})
    (HERE / 'evidence/figure_manifest.json').write_text(json.dumps(MANIFEST,indent=2)+'\n')
    print('REPORT_FIGURES_COMPLETE',len(MANIFEST),'figures')


if __name__ == '__main__':
    main()
