# src/analysis/config/condition_registry.py
"""
Single source of truth for all condition configurations used across:
- build_condition_comparisons() in general_utils.py
- pooled shuffle settings in process_bootstrap.py
- context comparison registry in run_context_comparisons.py

To add a new condition:
1. Define it in experiment_conditions (as usual)
2. Add a single entry here with whichever keys apply:
   - 'comparisons' (required): used by build_condition_comparisons
   - 'pooled_shuffle' (optional): used by process_bootstrap for pooled shuffle distributions
   - 'context_comparison' (optional): used by run_context_comparisons for true-vs-true overlays
   - 'block_permutation' (optional): the context comparison's permutation null
     (decoding/block_permutation.py): 'column', the metadata column holding the
     block label that is permuted, and 'strata', the columns it is permuted
     within, in each participant
   - 'subtraction_pairs' (optional): used by power_traces_dcc to compute (cond1 - cond2) evokeds
   - 'anova_factors' (optional): list of factor column names for ANOVA over the conditions
   - 'anova_interactions' (optional): list of dicts describing 2-way interactions to plot/test
"""

from src.analysis.config import experiment_conditions
from src.analysis.config.plotting_parameters import PROPORTION_COLORS

_INC = PROPORTION_COLORS['incongruentProportion']
_SW = PROPORTION_COLORS['switchProportion']

CONDITION_REGISTRY = {

    # =========================================================================
    # 1. Basic Stimulus & Task Comparisons
    # =========================================================================
    'stimulus_all_conditions': {
        'conditions_obj': experiment_conditions.stimulus_all_conditions,
        'comparisons': {}
    },
    
    'stimulus_conditions': {
        'conditions_obj': experiment_conditions.stimulus_conditions,
        'comparisons': {
            'BigLetter': ['bigS', 'bigH'],
            'SmallLetter': ['smallS', 'smallH'],
            'Task': ['taskG', 'taskL'],
        },
    },

    'stimulus_big_letter_conditions': {
        'conditions_obj': experiment_conditions.stimulus_big_letter_conditions,
        'comparisons': {
            'BigLetter': ['bigS', 'bigH'],
        },
    },

    'stimulus_small_letter_conditions': {
        'conditions_obj': experiment_conditions.stimulus_small_letter_conditions,
        'comparisons': {
            'SmallLetter': ['smallS', 'smallH'],
        },
    },

    'stimulus_task_conditions': {
        'conditions_obj': experiment_conditions.stimulus_task_conditions,
        'comparisons': {
            'Task': ['taskG', 'taskL'],
        },
    },

    # =========================================================================
    # 2. Congruency, Switch, and Error Comparisons
    # =========================================================================

    'stimulus_congruency_conditions': {
        'conditions_obj': experiment_conditions.stimulus_congruency_conditions,
        'comparisons': {
            'congruency': [['Stimulus_c'], ['Stimulus_i']],
        },
        # Single main effect, no interactions.
        'anova_factors': ['congruency'],
        'anova_interactions': [],
    },

    'stimulus_switch_type_conditions': {
        'conditions_obj': experiment_conditions.stimulus_switch_type_conditions,
        'comparisons': {
            'switchType': [['Stimulus_r'], ['Stimulus_s']],
        },
        # Single main effect, no interactions.
        'anova_factors': ['switchType'],
        'anova_interactions': [],
    },

    'stimulus_err_corr_conditions': {
        'conditions_obj': experiment_conditions.stimulus_err_corr_conditions,
        'comparisons': {
            'err_vs_corr': [['Stimulus_err'], ['Stimulus_corr']],
        },
    },

    'stimulus_iR_cS_err_conditions': {
        'conditions_obj': experiment_conditions.stimulus_iR_cS_err_conditions,
        'comparisons': {
            'iR_err_vs_cS_err': [['Stimulus_err_iR'], ['Stimulus_err_cS']],
        },
    },

    # =========================================================================
    # 3. LWPC / LWPS (List-Wide Proportions)
    # =========================================================================

    'stimulus_lwpc_conditions': {
        'conditions_obj': experiment_conditions.stimulus_lwpc_conditions,
        'comparisons': {
            'c25_vs_i25': ['c25', 'i25'],
            'c75_vs_i75': ['c75', 'i75'],
            'c25_vs_i75': ['c25', 'i75'],
            'c75_vs_i25': ['c75', 'i25'],
            'c25_vs_c75': ['c25', 'c75'],
            'i25_vs_i75': ['i25', 'i75'],
        },
        'subtraction_pairs': [
            ('Stimulus_i75', 'Stimulus_c75'),
            ('Stimulus_i25', 'Stimulus_c25')
        ],
        'pooled_shuffle': [
            {
                'key': 'lwpc_shuffle_accs_across_pooled_conditions',
                'strings_to_find': [['c25', 'c75'], ['i25', 'i75']],
            },
        ],
        'context_comparison': {
            'condition_name': 'LWPC',
            'condition_comparison_1': 'c25_vs_i25',
            'condition_comparison_2': 'c75_vs_i75',
            'pooled_shuffle_key': 'lwpc_shuffle_accs_across_pooled_conditions',
            'colors': {
                'c25_vs_i25': _INC[25],
                'c75_vs_i75': _INC[75],
                'lwpc_shuffle_accs_across_pooled_conditions_across_bootstraps': '#949494',
            },
            'linestyles': {
                'c25_vs_i25': '-',
                'c75_vs_i75': '-',
                'lwpc_shuffle_accs_across_pooled_conditions_across_bootstraps': '--',
            },
            'ylabel': 'Congruency Decoding Accuracy',
            'significance_label_1': '25% > 75% I',
            'significance_label_2': '75% > 25% I',
            'display_name': 'LWPC (pooled blocks)',
            'trace_labels': {
                'c25_vs_i25': '25% I',
                'c75_vs_i75': '75% I',
            },
        },
        'anova_factors': ['congruency', 'incongruentProportion'],
        'anova_interactions': [
            {
                'name': 'congruency_x_incongruentProportion',
                'factors': ['congruency', 'incongruentProportion'],
                'label': 'Congruency × Inc. Proportion (LWPC)',
            },
        ],
    },

    'stimulus_lwps_conditions': {
        'conditions_obj': experiment_conditions.stimulus_lwps_conditions,
        'comparisons': {
            's25_vs_r25': ['s25', 'r25'],
            's75_vs_r75': ['s75', 'r75'],
            's25_vs_r75': ['s25', 'r75'],
            's75_vs_r25': ['s75', 'r25'],
            's25_vs_s75': ['s25', 's75'],
            'r25_vs_r75': ['r25', 'r75'],
        },
        'subtraction_pairs': [
            ('Stimulus_s75', 'Stimulus_r75'),
            ('Stimulus_s25', 'Stimulus_r25')
        ],
        'pooled_shuffle': [
            {
                'key': 'lwps_shuffle_accs_across_pooled_conditions',
                'strings_to_find': [['s25', 's75'], ['r25', 'r75']],
            },
        ],
        'context_comparison': {
            'condition_name': 'LWPS',
            'condition_comparison_1': 's25_vs_r25',
            'condition_comparison_2': 's75_vs_r75',
            'pooled_shuffle_key': 'lwps_shuffle_accs_across_pooled_conditions',
            'colors': {
                's25_vs_r25': _SW[25],
                's75_vs_r75': _SW[75],
                'lwps_shuffle_accs_across_pooled_conditions_across_bootstraps': '#949494',
            },
            'linestyles': {
                's25_vs_r25': '-',
                's75_vs_r75': '-',
                'lwps_shuffle_accs_across_pooled_conditions_across_bootstraps': '--',
            },
            'ylabel': 'Switch Type Decoding Accuracy',
            'significance_label_1': '25% > 75% S',
            'significance_label_2': '75% > 25% S',
            'display_name': 'LWPS (pooled blocks)',
            'trace_labels': {
                's25_vs_r25': '25% S',
                's75_vs_r75': '75% S',
            },
        },
        'anova_factors': ['switchType', 'switchProportion'],
        'anova_interactions': [
            {
                'name': 'switchType_x_switchProportion',
                'factors': ['switchType', 'switchProportion'],
                'label': 'Switch Type × Switch Proportion (LWPS)',
            },
        ],
    },

    # =========================================================================
    # 4. Interaction: Task by Congruency / Switch
    # =========================================================================

    'stimulus_task_by_congruency_conditions': {
        'conditions_obj': experiment_conditions.stimulus_task_by_congruency_conditions,
        'comparisons': {
            'c_taskG_vs_c_taskL': ['Stimulus_c_taskG', 'Stimulus_c_taskL'],
            'i_taskG_vs_i_taskL': ['Stimulus_i_taskG', 'Stimulus_i_taskL'],
            'c_taskG_vs_i_taskG': ['Stimulus_c_taskG', 'Stimulus_i_taskG'],
            'c_taskL_vs_i_taskL': ['Stimulus_c_taskL', 'Stimulus_i_taskL'],
        },
        'pooled_shuffle': [
            {
                'key': 'task_by_congruency_shuffle_accs_across_pooled_conditions',
                'strings_to_find': [['taskG'], ['taskL']],
            },
        ],
        'context_comparison': {
            'condition_name': 'task_by_congruency',
            'condition_comparison_1': 'c_taskG_vs_c_taskL',
            'condition_comparison_2': 'i_taskG_vs_i_taskL',
            'pooled_shuffle_key': 'task_by_congruency_shuffle_accs_across_pooled_conditions',
            'colors': {
                'c_taskG_vs_c_taskL': '#05B0F0',
                'i_taskG_vs_i_taskL': '#0B4F8A',
                'task_by_congruency_shuffle_accs_across_pooled_conditions_across_bootstraps': '#949494',
            },
            'linestyles': {
                'c_taskG_vs_c_taskL': '-',
                'i_taskG_vs_i_taskL': '-',
                'task_by_congruency_shuffle_accs_across_pooled_conditions_across_bootstraps': '--',
            },
            'ylabel': 'Task Decoding Accuracy',
            'significance_label_1': 'Task (C) > Task (I)',
            'significance_label_2': 'Task (I) > Task (C)',
            'display_name': 'Task decoding by congruency',
            'trace_labels': {
                'c_taskG_vs_c_taskL': 'Congruent',
                'i_taskG_vs_i_taskL': 'Incongruent',
            },
        },
    },

    'stimulus_task_by_switch_type_conditions': {
        'conditions_obj': experiment_conditions.stimulus_task_by_switch_type_conditions,
        'comparisons': {
            'r_taskG_vs_r_taskL': ['Stimulus_r_taskG', 'Stimulus_r_taskL'],
            's_taskG_vs_s_taskL': ['Stimulus_s_taskG', 'Stimulus_s_taskL'],
            'r_taskG_vs_s_taskG': ['Stimulus_r_taskG', 'Stimulus_s_taskG'],
            'r_taskL_vs_s_taskL': ['Stimulus_r_taskL', 'Stimulus_s_taskL'],
        },
        'pooled_shuffle': [
            {
                'key': 'task_by_switch_type_shuffle_accs_across_pooled_conditions',
                'strings_to_find': [['taskG'], ['taskL']],
            },
        ],
        'context_comparison': {
            'condition_name': 'task_by_switch_type',
            'condition_comparison_1': 's_taskG_vs_s_taskL',
            'condition_comparison_2': 'r_taskG_vs_r_taskL',
            'pooled_shuffle_key': 'task_by_switch_type_shuffle_accs_across_pooled_conditions',
            'colors': {
                's_taskG_vs_s_taskL': '#05B0F0',
                'r_taskG_vs_r_taskL': '#0B4F8A',
                'task_by_switch_type_shuffle_accs_across_pooled_conditions_across_bootstraps': '#949494',
            },
            'linestyles': {
                's_taskG_vs_s_taskL': '-',
                'r_taskG_vs_r_taskL': '-',
                'task_by_switch_type_shuffle_accs_across_pooled_conditions_across_bootstraps': '--',
            },
            'ylabel': 'Task Decoding Accuracy',
            'significance_label_1': 'Task (S) > Task (R)',
            'significance_label_2': 'Task (R) > Task (S)',
            'display_name': 'Task decoding by switch type',
            'trace_labels': {
                's_taskG_vs_s_taskL': 'Switch',
                'r_taskG_vs_r_taskL': 'Repeat',
            },
        },
    },

    # =========================================================================
    # 5. Proportion Interactions (Congruency/Switch by Block Proportion)
    # =========================================================================

    'stimulus_congruency_by_switch_proportion_conditions': {
        'conditions_obj': experiment_conditions.stimulus_congruency_by_switch_proportion_conditions,
        'comparisons': {
            'c_in_25switchBlock_vs_i_in_25switchBlock': ['Stimulus_c_in_25switchBlock', 'Stimulus_i_in_25switchBlock'],
            'c_in_75switchBlock_vs_i_in_75switchBlock': ['Stimulus_c_in_75switchBlock', 'Stimulus_i_in_75switchBlock'],
            'c_in_25switchBlock_vs_i_in_75switchBlock': ['Stimulus_c_in_25switchBlock', 'Stimulus_i_in_75switchBlock'],
            'c_in_75switchBlock_vs_i_in_25switchBlock': ['Stimulus_c_in_75switchBlock', 'Stimulus_i_in_25switchBlock'],
            'c_in_25switchBlock_vs_c_in_75switchBlock': ['Stimulus_c_in_25switchBlock', 'Stimulus_c_in_75switchBlock'],
            'i_in_25switchBlock_vs_i_in_75switchBlock': ['Stimulus_i_in_25switchBlock', 'Stimulus_i_in_75switchBlock'],
        },
        'pooled_shuffle': [
            {
                'key': 'congruency_by_switch_proportion_shuffle_accs_across_pooled_conditions',
                'strings_to_find': [['c_in'], ['i_in']],
            },
        ],
        'context_comparison': {
            'condition_name': 'congruency_by_switch_proportion',
            'condition_comparison_1': 'c_in_25switchBlock_vs_i_in_25switchBlock',
            'condition_comparison_2': 'c_in_75switchBlock_vs_i_in_75switchBlock',
            'pooled_shuffle_key': 'congruency_by_switch_proportion_shuffle_accs_across_pooled_conditions',
            'colors': {
                'c_in_25switchBlock_vs_i_in_25switchBlock': _SW[25],
                'c_in_75switchBlock_vs_i_in_75switchBlock': _SW[75],
                'congruency_by_switch_proportion_shuffle_accs_across_pooled_conditions_across_bootstraps': '#949494',
            },
            'linestyles': {
                'c_in_25switchBlock_vs_i_in_25switchBlock': '-',
                'c_in_75switchBlock_vs_i_in_75switchBlock': '-',
                'congruency_by_switch_proportion_shuffle_accs_across_pooled_conditions_across_bootstraps': '--',
            },
            'ylabel': 'Congruency Decoding Accuracy',
            'significance_label_1': 'C/I (25% S) > C/I (75% S)',
            'significance_label_2': 'C/I (75% S) > C/I (25% S)',
            'display_name': 'Congruency by switch proportion (pooled blocks)',
            'trace_labels': {
                'c_in_25switchBlock_vs_i_in_25switchBlock': '25% S',
                'c_in_75switchBlock_vs_i_in_75switchBlock': '75% S',
            },
        },
        'anova_factors': ['congruency', 'switchProportion'],
        'anova_interactions': [
            {
                'name': 'congruency_x_switchProportion',
                'factors': ['congruency', 'switchProportion'],
                'label': 'Congruency × Switch Proportion',
            },
        ],
    },

    'stimulus_switch_type_by_incongruent_proportion_conditions': {
        'conditions_obj': experiment_conditions.stimulus_switch_type_by_incongruent_proportion_conditions,
        'comparisons': {
            's_in_25incongruentBlock_vs_r_in_25incongruentBlock': ['Stimulus_s_in_25incongruentBlock', 'Stimulus_r_in_25incongruentBlock'],
            's_in_75incongruentBlock_vs_r_in_75incongruentBlock': ['Stimulus_s_in_75incongruentBlock', 'Stimulus_r_in_75incongruentBlock'],
            's_in_25incongruentBlock_vs_r_in_75incongruentBlock': ['Stimulus_s_in_25incongruentBlock', 'Stimulus_r_in_75incongruentBlock'],
            's_in_75incongruentBlock_vs_r_in_25incongruentBlock': ['Stimulus_s_in_75incongruentBlock', 'Stimulus_r_in_25incongruentBlock'],
            's_in_25incongruentBlock_vs_s_in_75incongruentBlock': ['Stimulus_s_in_25incongruentBlock', 'Stimulus_s_in_75incongruentBlock'],
            'r_in_25incongruentBlock_vs_r_in_75incongruentBlock': ['Stimulus_r_in_25incongruentBlock', 'Stimulus_r_in_75incongruentBlock'],
        },
        'pooled_shuffle': [
            {
                'key': 'switch_type_by_incongruent_proportion_shuffle_accs_across_pooled_conditions',
                'strings_to_find': [['s_in'], ['r_in']],
            },
        ],
        'context_comparison': {
            'condition_name': 'switch_type_by_incongruent_proportion',
            'condition_comparison_1': 's_in_25incongruentBlock_vs_r_in_25incongruentBlock',
            'condition_comparison_2': 's_in_75incongruentBlock_vs_r_in_75incongruentBlock',
            'pooled_shuffle_key': 'switch_type_by_incongruent_proportion_shuffle_accs_across_pooled_conditions',
            'colors': {
                's_in_25incongruentBlock_vs_r_in_25incongruentBlock': _INC[25],
                's_in_75incongruentBlock_vs_r_in_75incongruentBlock': _INC[75],
                'switch_type_by_incongruent_proportion_shuffle_accs_across_pooled_conditions_across_bootstraps': '#949494',
            },
            'linestyles': {
                's_in_25incongruentBlock_vs_r_in_25incongruentBlock': '-',
                's_in_75incongruentBlock_vs_r_in_75incongruentBlock': '-',
                'switch_type_by_incongruent_proportion_shuffle_accs_across_pooled_conditions_across_bootstraps': '--',
            },
            'ylabel': 'Switch Type Decoding Accuracy',
            'significance_label_1': 'S/R (25% I) > S/R (75% I)',
            'significance_label_2': 'S/R (75% I) > S/R (25% I)',
            'display_name': 'Switch type by incongruent proportion (pooled blocks)',
            'trace_labels': {
                's_in_25incongruentBlock_vs_r_in_25incongruentBlock': '25% I',
                's_in_75incongruentBlock_vs_r_in_75incongruentBlock': '75% I',
            },
        },
        'anova_factors': ['switchType', 'incongruentProportion'],
        'anova_interactions': [
            {
                'name': 'switchType_x_incongruentProportion',
                'factors': ['switchType', 'incongruentProportion'],
                'label': 'Switch Type × Inc. Proportion',
            },
        ],
    },

    # =========================================================================
    # 6. Task by Proportion Blocks
    # =========================================================================

    'stimulus_task_by_incongruent_proportion_conditions': {
        'conditions_obj': experiment_conditions.stimulus_task_by_incongruent_proportion_conditions,
        'comparisons': {
            'taskG_in_25incongruentBlock_vs_taskG_in_75incongruentBlock': ['Stimulus_taskG_in_25incongruentBlock', 'Stimulus_taskG_in_75incongruentBlock'],
            'taskL_in_25incongruentBlock_vs_taskL_in_75incongruentBlock': ['Stimulus_taskL_in_25incongruentBlock', 'Stimulus_taskL_in_75incongruentBlock'],
            'taskG_in_25incongruentBlock_vs_taskL_in_25incongruentBlock': ['Stimulus_taskG_in_25incongruentBlock', 'Stimulus_taskL_in_25incongruentBlock'],
            'taskG_in_75incongruentBlock_vs_taskL_in_75incongruentBlock': ['Stimulus_taskG_in_75incongruentBlock', 'Stimulus_taskL_in_75incongruentBlock'],
        },
        'pooled_shuffle': [
            {
                'key': 'task_by_incongruent_proportion_shuffle_accs_across_pooled_conditions',
                'strings_to_find': [['taskG'], ['taskL']],
            },
        ],
        'context_comparison': {
            'condition_name': 'task_by_incongruent_proportion',
            'condition_comparison_1': 'taskG_in_25incongruentBlock_vs_taskL_in_25incongruentBlock',
            'condition_comparison_2': 'taskG_in_75incongruentBlock_vs_taskL_in_75incongruentBlock',
            'pooled_shuffle_key': 'task_by_incongruent_proportion_shuffle_accs_across_pooled_conditions',
            'colors': {
                'taskG_in_25incongruentBlock_vs_taskL_in_25incongruentBlock': _INC[25],
                'taskG_in_75incongruentBlock_vs_taskL_in_75incongruentBlock': _INC[75],
                'task_by_incongruent_proportion_shuffle_accs_across_pooled_conditions_across_bootstraps': '#949494',
            },
            'linestyles': {
                'taskG_in_25incongruentBlock_vs_taskL_in_25incongruentBlock': '-',
                'taskG_in_75incongruentBlock_vs_taskL_in_75incongruentBlock': '-',
                'task_by_incongruent_proportion_shuffle_accs_across_pooled_conditions_across_bootstraps': '--',
            },
            'ylabel': 'Task Decoding Accuracy',
            'significance_label_1': 'Task (25% I) > Task (75% I)',
            'significance_label_2': 'Task (75% I) > Task (25% I)',
            'display_name': 'Task decoding by incongruent proportion',
            'trace_labels': {
                'taskG_in_25incongruentBlock_vs_taskL_in_25incongruentBlock': '25% I',
                'taskG_in_75incongruentBlock_vs_taskL_in_75incongruentBlock': '75% I',
            },
        },
    },

    'stimulus_task_by_switch_proportion_conditions': {
        'conditions_obj': experiment_conditions.stimulus_task_by_switch_proportion_conditions,
        'comparisons': {
            'taskG_in_25switchBlock_vs_taskG_in_75switchBlock': ['Stimulus_taskG_in_25switchBlock', 'Stimulus_taskG_in_75switchBlock'],
            'taskL_in_25switchBlock_vs_taskL_in_75switchBlock': ['Stimulus_taskL_in_25switchBlock', 'Stimulus_taskL_in_75switchBlock'],
            'taskG_in_25switchBlock_vs_taskL_in_25switchBlock': ['Stimulus_taskG_in_25switchBlock', 'Stimulus_taskL_in_25switchBlock'],
            'taskG_in_75switchBlock_vs_taskL_in_75switchBlock': ['Stimulus_taskG_in_75switchBlock', 'Stimulus_taskL_in_75switchBlock'],
        },
        'pooled_shuffle': [
            {
                'key': 'task_by_switch_proportion_shuffle_accs_across_pooled_conditions',
                'strings_to_find': [['taskG'], ['taskL']],
            },
        ],
        'context_comparison': {
            'condition_name': 'task_by_switch_proportion',
            'condition_comparison_1': 'taskG_in_25switchBlock_vs_taskL_in_25switchBlock',
            'condition_comparison_2': 'taskG_in_75switchBlock_vs_taskL_in_75switchBlock',
            'pooled_shuffle_key': 'task_by_switch_proportion_shuffle_accs_across_pooled_conditions',
            'colors': {
                'taskG_in_25switchBlock_vs_taskL_in_25switchBlock': _SW[25],
                'taskG_in_75switchBlock_vs_taskL_in_75switchBlock': _SW[75],
                'task_by_switch_proportion_shuffle_accs_across_pooled_conditions_across_bootstraps': '#949494',
            },
            'linestyles': {
                'taskG_in_25switchBlock_vs_taskL_in_25switchBlock': '-',
                'taskG_in_75switchBlock_vs_taskL_in_75switchBlock': '-',
                'task_by_switch_proportion_shuffle_accs_across_pooled_conditions_across_bootstraps': '--',
            },
            'ylabel': 'Task Decoding Accuracy',
            'significance_label_1': 'Task (25% S) > Task (75% S)',
            'significance_label_2': 'Task (75% S) > Task (25% S)',
            'display_name': 'Task decoding by switch proportion',
            'trace_labels': {
                'taskG_in_25switchBlock_vs_taskL_in_25switchBlock': '25% S',
                'taskG_in_75switchBlock_vs_taskL_in_75switchBlock': '75% S',
            },
        },
    },

    # =========================================================================
    # 7. Full Experiment Conditions (multiple pooled shuffles, no context comparison)
    # =========================================================================

    'stimulus_experiment_conditions': {
        'conditions_obj': experiment_conditions.stimulus_experiment_conditions,
        'comparisons': {
            # NOTE: This entry exists in get_conditions_save_name but build_condition_comparisons
            # does not have an entry for it. Add comparisons here if/when needed.
        },
        'pooled_shuffle': [
            {
                'key': 'congruency_pooled_shuffle',
                'strings_to_find': [['c25', 'c75'], ['i25', 'i75']],
            },
            {
                'key': 'switchType_pooled_shuffle',
                'strings_to_find': [['s25', 's75'], ['r25', 'r75']],
            },
        ],
        # ANOVA over the full 2x2x2x2 design (16 conditions)
        'anova_factors': ['congruency', 'incongruentProportion', 'switchType', 'switchProportion'],
        # Two-way interactions to test with cluster correction across time, and to
        # plot as 4-trace single-interaction plots
        # Each entry: name, factors (length 2), and human-readable label/ylabel for plots.
        'anova_interactions': [
            {
                'name': 'congruency_x_incongruentProportion',
                'factors': ['congruency', 'incongruentProportion'],
                'label': 'Congruency × Inc. Proportion',
            },
            {
                'name': 'switchType_x_switchProportion',
                'factors': ['switchType', 'switchProportion'],
                'label': 'Switch Type × Switch Proportion',
            },
            {
                'name': 'congruency_x_switchProportion',
                'factors': ['congruency', 'switchProportion'],
                'label': 'Congruency × Switch Proportion',
            },
            {
                'name': 'switchType_x_incongruentProportion',
                'factors': ['switchType', 'incongruentProportion'],
                'label': 'Switch Type × Inc. Proportion',
            },
        ],
    },

    # =========================================================================
    # 8. Block-Specific Congruency (A, B, C, D)
    # =========================================================================

    'stimulus_congruency_blockA_conditions': {
        'conditions_obj': experiment_conditions.stimulus_congruency_blockA_conditions,
        'comparisons': {
            'Stimulus_c_blockA_vs_Stimulus_i_blockA': ['Stimulus_c_blockA', 'Stimulus_i_blockA'],
        },
        'pooled_shuffle': [
            {
                'key': 'congruency_blockA_shuffle',
                'strings_to_find': [['Stimulus_c'], ['Stimulus_i']],
            },
        ],
    },

    'stimulus_congruency_blockB_conditions': {
        'conditions_obj': experiment_conditions.stimulus_congruency_blockB_conditions,
        'comparisons': {
            'Stimulus_c_blockB_vs_Stimulus_i_blockB': ['Stimulus_c_blockB', 'Stimulus_i_blockB'],
        },
        'pooled_shuffle': [
            {
                'key': 'congruency_blockB_shuffle',
                'strings_to_find': [['Stimulus_c'], ['Stimulus_i']],
            },
        ],
    },

    'stimulus_congruency_blockC_conditions': {
        'conditions_obj': experiment_conditions.stimulus_congruency_blockC_conditions,
        'comparisons': {
            'Stimulus_c_blockC_vs_Stimulus_i_blockC': ['Stimulus_c_blockC', 'Stimulus_i_blockC'],
        },
        'pooled_shuffle': [
            {
                'key': 'congruency_blockC_shuffle',
                'strings_to_find': [['Stimulus_c'], ['Stimulus_i']],
            },
        ],
    },

    'stimulus_congruency_blockD_conditions': {
        'conditions_obj': experiment_conditions.stimulus_congruency_blockD_conditions,
        'comparisons': {
            'Stimulus_c_blockD_vs_Stimulus_i_blockD': ['Stimulus_c_blockD', 'Stimulus_i_blockD'],
        },
        'pooled_shuffle': [
            {
                'key': 'congruency_blockD_shuffle',
                'strings_to_find': [['Stimulus_c'], ['Stimulus_i']],
            },
        ],
    },

    # =========================================================================
    # 9. Block-Specific Switch Type (A, B, C, D)
    # =========================================================================

    'stimulus_switchType_blockA_conditions': {
        'conditions_obj': experiment_conditions.stimulus_switchType_blockA_conditions,
        'comparisons': {
            'Stimulus_s_blockA_vs_Stimulus_r_blockA': ['Stimulus_s_blockA', 'Stimulus_r_blockA'],
        },
        'pooled_shuffle': [
            {
                'key': 'switchType_blockA_shuffle',
                'strings_to_find': [['Stimulus_s'], ['Stimulus_r']],
            },
        ],
    },

    'stimulus_switchType_blockB_conditions': {
        'conditions_obj': experiment_conditions.stimulus_switchType_blockB_conditions,
        'comparisons': {
            'Stimulus_s_blockB_vs_Stimulus_r_blockB': ['Stimulus_s_blockB', 'Stimulus_r_blockB'],
        },
        'pooled_shuffle': [
            {
                'key': 'switchType_blockB_shuffle',
                'strings_to_find': [['Stimulus_s'], ['Stimulus_r']],
            },
        ],
    },

    'stimulus_switchType_blockC_conditions': {
        'conditions_obj': experiment_conditions.stimulus_switchType_blockC_conditions,
        'comparisons': {
            'Stimulus_s_blockC_vs_Stimulus_r_blockC': ['Stimulus_s_blockC', 'Stimulus_r_blockC'],
        },
        'pooled_shuffle': [
            {
                'key': 'switchType_blockC_shuffle',
                'strings_to_find': [['Stimulus_s'], ['Stimulus_r']],
            },
        ],
    },

    'stimulus_switchType_blockD_conditions': {
        'conditions_obj': experiment_conditions.stimulus_switchType_blockD_conditions,
        'comparisons': {
            'Stimulus_s_blockD_vs_Stimulus_r_blockD': ['Stimulus_s_blockD', 'Stimulus_r_blockD'],
        },
        'pooled_shuffle': [
            {
                'key': 'switchType_blockD_shuffle',
                'strings_to_find': [['Stimulus_s'], ['Stimulus_r']],
            },
        ],
    },
    
    # =========================================================================
    # 10. Main Effects (just names, no comparisons)
    # =========================================================================
    'stimulus_main_effect_conditions': {
        'conditions_obj': experiment_conditions.stimulus_main_effect_conditions,
        'comparisons': {},
    },
    'response_conditions': {
        'conditions_obj': experiment_conditions.response_conditions,
        'comparisons': {},
    },
    'response_experiment_conditions': {
        'conditions_obj': experiment_conditions.response_experiment_conditions,
        'comparisons': {},
    },
    'response_big_letter_conditions': {
        'conditions_obj': experiment_conditions.response_big_letter_conditions,
        'comparisons': {},
    },
    'response_small_letter_conditions': {
        'conditions_obj': experiment_conditions.response_small_letter_conditions,
        'comparisons': {},
    },
    'response_task_conditions': {
        'conditions_obj': experiment_conditions.response_task_conditions,
        'comparisons': {},
    },
    'response_congruency_conditions': {
        'conditions_obj': experiment_conditions.response_congruency_conditions,
        'comparisons': {},
    },
    'response_switch_type_conditions': {
        'conditions_obj': experiment_conditions.response_switch_type_conditions,
        'comparisons': {},
    },
    'response_err_corr_conditions': {
        'conditions_obj': experiment_conditions.response_err_corr_conditions,
        'comparisons': {
            'err_vs_corr': [['Response_err'], ['Response_corr']],
        },
    },
    'response_congruency_by_switch_proportion_conditions': {
        'conditions_obj': experiment_conditions.response_congruency_by_switch_proportion_conditions,
        'comparisons': {},
    },
    'response_switch_type_by_incongruent_proportion_conditions': {
        'conditions_obj': experiment_conditions.response_switch_type_by_incongruent_proportion_conditions,
        'comparisons': {},
    },
    'response_iR_cS_err_conditions': {
        'conditions_obj': experiment_conditions.response_iR_cS_err_conditions,
        'comparisons': {},
    },
    
    
# =========================================================================
# Block-balanced Analysis 1: LWPC — decode i vs c, stratified by inc_prop
# =========================================================================
'stimulus_lwpc_block_balanced_conditions': {
    'conditions_obj': experiment_conditions.stimulus_congruency_by_block_conditions,
    'balance_strata': True,
    # Full-factorial ANOVA over the 8 block cells. Because every cell is one
    # block type and every factor is a term in the model, the 2-way terms are
    # equal-weight (unweighted marginal) contrasts -- a block-level tonic
    # difference enters both levels of the tested factor identically and cancels.
    # This is what the pooled 4-condition sets
    # (stimulus_congruency_by_switch_proportion_conditions et al.) cannot do:
    # there each cell is a raw union of BIDS events, so the congruent cell is
    # ~3:1 inc25-block trials while the incongruent cell is ~1:3, and the block
    # offset rides into the contrast at every timepoint, baseline included.
    'anova_factors': ['congruency', 'incongruentProportion', 'switchProportion'],
    'anova_interactions': [
        {
            'name': 'congruency_x_incongruentProportion',
            'factors': ['congruency', 'incongruentProportion'],
            'label': 'Congruency × Inc. Proportion (block-balanced)',
        },
        {
            'name': 'congruency_x_switchProportion',
            'factors': ['congruency', 'switchProportion'],
            'label': 'Congruency × Switch Proportion (block-balanced)',
        },
    ],
    'comparisons': {
        # inc_prop=25 → MC blocks (MC_MR, MC_MS)
        'i_vs_c_at_inc25': [
            ['Stimulus_i_MC_MR', 'Stimulus_i_MC_MS'],
            ['Stimulus_c_MC_MR', 'Stimulus_c_MC_MS'],
        ],
        # inc_prop=75 → MI blocks (MI_MR, MI_MS)
        'i_vs_c_at_inc75': [
            ['Stimulus_i_MI_MR', 'Stimulus_i_MI_MS'],
            ['Stimulus_c_MI_MR', 'Stimulus_c_MI_MS'],
        ],
    },
    'pooled_shuffle': [
        {
            'key': 'lwpc_block_balanced_shuffle',
            'strings_to_find': [
                ['Stimulus_c_MI_MR', 'Stimulus_c_MI_MS',
                 'Stimulus_c_MC_MR', 'Stimulus_c_MC_MS'],
                ['Stimulus_i_MI_MR', 'Stimulus_i_MI_MS',
                 'Stimulus_i_MC_MR', 'Stimulus_i_MC_MS'],
            ],
        },
    ],
    'context_comparison': {
        'condition_name': 'LWPC_block_balanced',
        'condition_comparison_1': 'i_vs_c_at_inc25',
        'condition_comparison_2': 'i_vs_c_at_inc75',
        'pooled_shuffle_key': 'lwpc_block_balanced_shuffle',
        'colors': {
            'i_vs_c_at_inc25': _INC[25],
            'i_vs_c_at_inc75': _INC[75],
            'lwpc_block_balanced_shuffle_across_bootstraps': '#949494',
        },
        'linestyles': {
            'i_vs_c_at_inc25': '-',
            'i_vs_c_at_inc75': '-',
            'lwpc_block_balanced_shuffle_across_bootstraps': '--',
        },
        'ylabel': 'Congruency Decoding Accuracy',
        'significance_label_1': '25% I > 75% I',
        'significance_label_2': '75% I > 25% I',
        'display_name': 'LWPC',
        'trace_labels': {
            'i_vs_c_at_inc25': '25% I',
            'i_vs_c_at_inc75': '75% I',
        },
    },
    # Which block a trial came from is shuffled among trials that share every
    # other design factor, so each condition keeps its trial count and mix.
    'block_permutation': {
        'column': 'incongruent_proportion',
        'strata': ['congruency', 'task_sequence', 'switch_proportion'],
    },
},

# =========================================================================
# Block-balanced Analysis 2: LWPS — decode s vs r, stratified by switch_prop
# =========================================================================
'stimulus_lwps_block_balanced_conditions': {
    'conditions_obj': experiment_conditions.stimulus_switch_type_by_block_conditions,
    'balance_strata': True,
    # Full-factorial ANOVA over the 8 block cells. Because every cell is one
    # block type and every factor is a term in the model, the 2-way terms are
    # equal-weight (unweighted marginal) contrasts -- a block-level tonic
    # difference enters both levels of the tested factor identically and cancels.
    # This is what the pooled 4-condition sets
    # (stimulus_congruency_by_switch_proportion_conditions et al.) cannot do:
    # there each cell is a raw union of BIDS events, so the switch cell is
    # ~1:3 sw25-block trials while the repeat cell is ~3:1, and the block
    # offset rides into the contrast at every timepoint, baseline included.
    'anova_factors': ['switchType', 'incongruentProportion', 'switchProportion'],
    'anova_interactions': [
        {
            'name': 'switchType_x_switchProportion',
            'factors': ['switchType', 'switchProportion'],
            'label': 'Switch Type × Switch Proportion (block-balanced)',
        },
        {
            'name': 'switchType_x_incongruentProportion',
            'factors': ['switchType', 'incongruentProportion'],
            'label': 'Switch Type × Inc. Proportion (block-balanced)',
        },
    ],
    'comparisons': {
        # switch_prop=25 → MR blocks (MI_MR, MC_MR)
        's_vs_r_at_sw25': [
            ['Stimulus_s_MI_MR', 'Stimulus_s_MC_MR'],
            ['Stimulus_r_MI_MR', 'Stimulus_r_MC_MR'],
        ],
        # switch_prop=75 → MS blocks (MI_MS, MC_MS)
        's_vs_r_at_sw75': [
            ['Stimulus_s_MI_MS', 'Stimulus_s_MC_MS'],
            ['Stimulus_r_MI_MS', 'Stimulus_r_MC_MS'],
        ],
    },
    'pooled_shuffle': [
        {
            'key': 'lwps_block_balanced_shuffle',
            'strings_to_find': [
                ['Stimulus_s_MI_MR', 'Stimulus_s_MI_MS',
                 'Stimulus_s_MC_MR', 'Stimulus_s_MC_MS'],
                ['Stimulus_r_MI_MR', 'Stimulus_r_MI_MS',
                 'Stimulus_r_MC_MR', 'Stimulus_r_MC_MS'],
            ],
        },
    ],
    'context_comparison': {
        'condition_name': 'LWPS_block_balanced',
        'condition_comparison_1': 's_vs_r_at_sw25',
        'condition_comparison_2': 's_vs_r_at_sw75',
        'pooled_shuffle_key': 'lwps_block_balanced_shuffle',
        'colors': {
            's_vs_r_at_sw25': _SW[25],
            's_vs_r_at_sw75': _SW[75],
            'lwps_block_balanced_shuffle_across_bootstraps': '#949494',
        },
        'linestyles': {
            's_vs_r_at_sw25': '-',
            's_vs_r_at_sw75': '-',
            'lwps_block_balanced_shuffle_across_bootstraps': '--',
        },
        'ylabel': 'Switch Type Decoding Accuracy',
        'significance_label_1': '25% S > 75% S',
        'significance_label_2': '75% S > 25% S',
        'display_name': 'LWPS',
        'trace_labels': {
            's_vs_r_at_sw25': '25% S',
            's_vs_r_at_sw75': '75% S',
        },
    },
    'block_permutation': {
        'column': 'switch_proportion',
        'strata': ['task_sequence', 'congruency', 'incongruent_proportion'],
    },
},

# =========================================================================
# Block-balanced Analysis 3: congruency × switch_prop —
#   decode i vs c, stratified by switch_prop
# =========================================================================
'stimulus_congruency_by_switch_prop_block_balanced_conditions': {
    'conditions_obj': experiment_conditions.stimulus_congruency_by_block_conditions,
    'balance_strata': True,
    # Full-factorial ANOVA over the 8 block cells. Because every cell is one
    # block type and every factor is a term in the model, the 2-way terms are
    # equal-weight (unweighted marginal) contrasts -- a block-level tonic
    # difference enters both levels of the tested factor identically and cancels.
    # This is what the pooled 4-condition sets
    # (stimulus_congruency_by_switch_proportion_conditions et al.) cannot do:
    # there each cell is a raw union of BIDS events, so the congruent cell is
    # ~3:1 inc25-block trials while the incongruent cell is ~1:3, and the block
    # offset rides into the contrast at every timepoint, baseline included.
    'anova_factors': ['congruency', 'incongruentProportion', 'switchProportion'],
    'anova_interactions': [
        {
            'name': 'congruency_x_incongruentProportion',
            'factors': ['congruency', 'incongruentProportion'],
            'label': 'Congruency × Inc. Proportion (block-balanced)',
        },
        {
            'name': 'congruency_x_switchProportion',
            'factors': ['congruency', 'switchProportion'],
            'label': 'Congruency × Switch Proportion (block-balanced)',
        },
    ],
    'comparisons': {
        # switch_prop=25 → MR blocks (MI_MR, MC_MR)
        'i_vs_c_at_sw25': [
            ['Stimulus_i_MI_MR', 'Stimulus_i_MC_MR'],
            ['Stimulus_c_MI_MR', 'Stimulus_c_MC_MR'],
        ],
        # switch_prop=75 → MS blocks (MI_MS, MC_MS)
        'i_vs_c_at_sw75': [
            ['Stimulus_i_MI_MS', 'Stimulus_i_MC_MS'],
            ['Stimulus_c_MI_MS', 'Stimulus_c_MC_MS'],
        ],
    },
    'pooled_shuffle': [
        {
            'key': 'congruency_by_switch_prop_block_balanced_shuffle',
            'strings_to_find': [
                ['Stimulus_c_MI_MR', 'Stimulus_c_MI_MS',
                 'Stimulus_c_MC_MR', 'Stimulus_c_MC_MS'],
                ['Stimulus_i_MI_MR', 'Stimulus_i_MI_MS',
                 'Stimulus_i_MC_MR', 'Stimulus_i_MC_MS'],
            ],
        },
    ],
    'context_comparison': {
        'condition_name': 'congruency_by_switch_prop_block_balanced',
        'condition_comparison_1': 'i_vs_c_at_sw25',
        'condition_comparison_2': 'i_vs_c_at_sw75',
        'pooled_shuffle_key': 'congruency_by_switch_prop_block_balanced_shuffle',
        'colors': {
            'i_vs_c_at_sw25': _SW[25],
            'i_vs_c_at_sw75': _SW[75],
            'congruency_by_switch_prop_block_balanced_shuffle_across_bootstraps': '#949494',
        },
        'linestyles': {
            'i_vs_c_at_sw25': '-',
            'i_vs_c_at_sw75': '-',
            'congruency_by_switch_prop_block_balanced_shuffle_across_bootstraps': '--',
        },
        'ylabel': 'Congruency Decoding Accuracy',
        'significance_label_1': 'C/I (25% S) > C/I (75% S)',
        'significance_label_2': 'C/I (75% S) > C/I (25% S)',
        'display_name': 'Congruency by switch proportion',
        'trace_labels': {
            'i_vs_c_at_sw25': '25% S',
            'i_vs_c_at_sw75': '75% S',
        },
    },
    # As LWPS's: switch-proportion block shuffled among trials that share the
    # other three design factors (added 2026-11-30 so the cross-effect panels
    # use the same test as the LWPC / LWPS panels).
    'block_permutation': {
        'column': 'switch_proportion',
        'strata': ['congruency', 'task_sequence', 'incongruent_proportion'],
    },
},

# =========================================================================
# Block-balanced Analysis 4: switch_type × inc_prop —
#   decode s vs r, stratified by inc_prop
# =========================================================================
'stimulus_switch_type_by_inc_prop_block_balanced_conditions': {
    'conditions_obj': experiment_conditions.stimulus_switch_type_by_block_conditions,
    'balance_strata': True,
    # Full-factorial ANOVA over the 8 block cells. Because every cell is one
    # block type and every factor is a term in the model, the 2-way terms are
    # equal-weight (unweighted marginal) contrasts -- a block-level tonic
    # difference enters both levels of the tested factor identically and cancels.
    # This is what the pooled 4-condition sets
    # (stimulus_congruency_by_switch_proportion_conditions et al.) cannot do:
    # there each cell is a raw union of BIDS events, so the switch cell is
    # ~1:3 sw25-block trials while the repeat cell is ~3:1, and the block
    # offset rides into the contrast at every timepoint, baseline included.
    'anova_factors': ['switchType', 'incongruentProportion', 'switchProportion'],
    'anova_interactions': [
        {
            'name': 'switchType_x_switchProportion',
            'factors': ['switchType', 'switchProportion'],
            'label': 'Switch Type × Switch Proportion (block-balanced)',
        },
        {
            'name': 'switchType_x_incongruentProportion',
            'factors': ['switchType', 'incongruentProportion'],
            'label': 'Switch Type × Inc. Proportion (block-balanced)',
        },
    ],
    'comparisons': {
        # inc_prop=25 → MC blocks (MC_MR, MC_MS)
        's_vs_r_at_inc25': [
            ['Stimulus_s_MC_MR', 'Stimulus_s_MC_MS'],
            ['Stimulus_r_MC_MR', 'Stimulus_r_MC_MS'],
        ],
        # inc_prop=75 → MI blocks (MI_MR, MI_MS)
        's_vs_r_at_inc75': [
            ['Stimulus_s_MI_MR', 'Stimulus_s_MI_MS'],
            ['Stimulus_r_MI_MR', 'Stimulus_r_MI_MS'],
        ],
    },
    'pooled_shuffle': [
        {
            'key': 'switch_type_by_inc_prop_block_balanced_shuffle',
            'strings_to_find': [
                ['Stimulus_s_MI_MR', 'Stimulus_s_MI_MS',
                 'Stimulus_s_MC_MR', 'Stimulus_s_MC_MS'],
                ['Stimulus_r_MI_MR', 'Stimulus_r_MI_MS',
                 'Stimulus_r_MC_MR', 'Stimulus_r_MC_MS'],
            ],
        },
    ],
    'context_comparison': {
        'condition_name': 'switch_type_by_inc_prop_block_balanced',
        'condition_comparison_1': 's_vs_r_at_inc25',
        'condition_comparison_2': 's_vs_r_at_inc75',
        'pooled_shuffle_key': 'switch_type_by_inc_prop_block_balanced_shuffle',
        'colors': {
            's_vs_r_at_inc25': _INC[25],
            's_vs_r_at_inc75': _INC[75],
            'switch_type_by_inc_prop_block_balanced_shuffle_across_bootstraps': '#949494',
        },
        'linestyles': {
            's_vs_r_at_inc25': '-',
            's_vs_r_at_inc75': '-',
            'switch_type_by_inc_prop_block_balanced_shuffle_across_bootstraps': '--',
        },
        'ylabel': 'Switch Type Decoding Accuracy',
        'significance_label_1': 'S/R (25% I) > S/R (75% I)',
        'significance_label_2': 'S/R (75% I) > S/R (25% I)',
        'display_name': 'Switch type by incongruent proportion',
        'trace_labels': {
            's_vs_r_at_inc25': '25% I',
            's_vs_r_at_inc75': '75% I',
        },
    },
    # As LWPC's: incongruent-proportion block shuffled among trials that share
    # the other three design factors (added 2026-11-30, see above).
    'block_permutation': {
        'column': 'incongruent_proportion',
        'strata': ['task_sequence', 'congruency', 'switch_proportion'],
    },
},

# =========================================================================
# Block-balanced main effects (added 2026-11-30, Fig 3 main-effect decoding):
#   i vs c (or s vs r) over all four blocks, true vs shuffle. Each class is
#   the four block cells and balance_strata subsamples them to one size, so
#   every block weighs the same in both classes: a block difference cannot
#   leak into the main effect (it can in stimulus_congruency_conditions /
#   stimulus_switch_type_conditions, whose i trials come mostly from 75 % I
#   blocks). The decoding analogue of paper_panels.py's equal-weight
#   main-effect power traces.
# =========================================================================
'stimulus_congruency_block_balanced_conditions': {
    'conditions_obj': experiment_conditions.stimulus_congruency_by_block_conditions,
    'balance_strata': True,
    'comparisons': {
        'i_vs_c': [
            ['Stimulus_i_MI_MR', 'Stimulus_i_MI_MS', 'Stimulus_i_MC_MR', 'Stimulus_i_MC_MS'],
            ['Stimulus_c_MI_MR', 'Stimulus_c_MI_MS', 'Stimulus_c_MC_MR', 'Stimulus_c_MC_MS'],
        ],
    },
},

'stimulus_switch_type_block_balanced_conditions': {
    'conditions_obj': experiment_conditions.stimulus_switch_type_by_block_conditions,
    'balance_strata': True,
    'comparisons': {
        's_vs_r': [
            ['Stimulus_s_MI_MR', 'Stimulus_s_MI_MS', 'Stimulus_s_MC_MR', 'Stimulus_s_MC_MS'],
            ['Stimulus_r_MI_MR', 'Stimulus_r_MI_MS', 'Stimulus_r_MC_MR', 'Stimulus_r_MC_MS'],
        ],
    },
},
# =========================================================================
# 11. Direct Block Decoding (A vs B vs C vs D)
# =========================================================================

'stimulus_block_pairwise_conditions': {
    'conditions_obj': experiment_conditions.stimulus_all_block_conditions,
    'comparisons': {
        'Stimulus_blockA_vs_Stimulus_blockB': ['Stimulus_blockA', 'Stimulus_blockB'],
        'Stimulus_blockA_vs_Stimulus_blockC': ['Stimulus_blockA', 'Stimulus_blockC'],
        'Stimulus_blockA_vs_Stimulus_blockD': ['Stimulus_blockA', 'Stimulus_blockD'],
        'Stimulus_blockB_vs_Stimulus_blockC': ['Stimulus_blockB', 'Stimulus_blockC'],
        'Stimulus_blockB_vs_Stimulus_blockD': ['Stimulus_blockB', 'Stimulus_blockD'],
        'Stimulus_blockC_vs_Stimulus_blockD': ['Stimulus_blockC', 'Stimulus_blockD'],
    },
},

'stimulus_block_multiclass_conditions': {
    'conditions_obj': experiment_conditions.stimulus_all_block_conditions,
    # A single "comparison" with len > 2 -- the existing decoder pipeline reads
    # n_cats from the label set so a 4-element list flows through as 4-class.
    'comparisons': {
        'Stimulus_blockABCD': [
            'Stimulus_blockA', 'Stimulus_blockB',
            'Stimulus_blockC', 'Stimulus_blockD',
        ],
    },
    'pooled_shuffle': [
        {
            'key': 'block_multiclass_shuffle',
            'strings_to_find': [
                ['Stimulus_blockA'], ['Stimulus_blockB'],
                ['Stimulus_blockC'], ['Stimulus_blockD'],
            ],
        },
    ],
},

}



# =============================================================================
# Helper functions for consumers
# =============================================================================

def get_comparisons(condition_name):
    return CONDITION_REGISTRY[condition_name]['comparisons']

def get_pooled_shuffle_settings(condition_name):
    entry = CONDITION_REGISTRY.get(condition_name, {})
    return [(s['key'], s['strings_to_find']) for s in entry.get('pooled_shuffle', [])]

def get_context_comparison_kwargs(condition_name):
    entry = CONDITION_REGISTRY.get(condition_name)
    if entry is None:
        return None
    return entry.get('context_comparison')

def get_block_permutation_settings(condition_name):
    """``{'column', 'strata'}`` of the set's block permutation, or None."""
    return CONDITION_REGISTRY.get(condition_name, {}).get('block_permutation')

def get_trace_labels(condition_name):
    """``{comparison key: short legend label}`` for figures, possibly empty.

    Without these a legend shows raw comparison keys, which is how a decoding
    panel ended up with ``i_vs_c_at_inc25`` and
    ``lwpc_block_balanced_shuffle_accs_across_pooled_conditions_across_bootstraps``
    written across it.
    """
    entry = CONDITION_REGISTRY.get(condition_name, {})
    return dict(entry.get('context_comparison', {}).get('trace_labels', {}))


def get_display_name(condition_name):
    """Short analysis name for a figure title, e.g. ``'LWPC'``."""
    entry = CONDITION_REGISTRY.get(condition_name, {})
    context = entry.get('context_comparison', {})
    return (context.get('display_name')
            or context.get('condition_name')
            or str(condition_name).replace('stimulus_', '').replace('_conditions', '').replace('_', ' '))


def get_balance_strata(condition_name):
    entry = CONDITION_REGISTRY.get(condition_name)
    return True if entry is None else entry.get('balance_strata', True)

def get_conditions_obj(condition_name):
    return CONDITION_REGISTRY[condition_name]['conditions_obj']

def get_subtraction_pairs(condition_name):
    """
    List of (cond1, cond2) tuples to subtract for difference-evoked plotting. May be empty.
    """
    entry = CONDITION_REGISTRY.get(condition_name, {})
    return list(entry.get('subtraction_pairs', []))

def get_anova_factors(condition_name):
    """List of factor column names defined for ANOVA over this condition set, or None."""
    entry = CONDITION_REGISTRY.get(condition_name, {})
    return entry.get('anova_factors')

def get_anova_interactions(condition_name):
    """List of 2-way interaction dicts to test/plot for this condition set, or [] if none."""
    entry = CONDITION_REGISTRY.get(condition_name, {})
    return list(entry.get('anova_interactions', [])) 