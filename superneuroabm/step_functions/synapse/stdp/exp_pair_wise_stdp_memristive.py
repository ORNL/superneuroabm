from cupyx import jit
from sagesim.math_utils import rand_normal, clamp
from superneuroabm.step_functions.synapse.util import get_soma_spike


@jit.rawkernel(device="cuda")
def exp_pair_wise_stdp_memristive(
    tick,
    agent_index,
    dt,
    I_bias,
    agent_ids,
    breeds,
    locations,
    synapse_params,
    learning_params,
    internal_states,
    learning_internal_states,
    synapse_history,
    input_spikes_tensor,
    output_spikes_tensor,
    internal_states_buffer,
    learning_internal_states_buffer,
):
    t_current = int(tick)
    pre_trace  = learning_internal_states[agent_index][0]
    post_trace = learning_internal_states[agent_index][1]
    dW         = learning_internal_states[agent_index][2]

    # =========================
    # ---- Connectivity -------
    # =========================
    pre_soma_index  = locations[agent_index][0]
    post_soma_index = locations[agent_index][1]

    pre_spike = get_soma_spike(
        tick, agent_index, dt, I_bias,
        agent_ids, pre_soma_index,
        t_current, input_spikes_tensor,
        output_spikes_tensor
    )

    post_spike = get_soma_spike(
        tick, agent_index, dt, I_bias,
        agent_ids, post_soma_index,
        t_current, input_spikes_tensor,
        output_spikes_tensor
    )

    # Idle fast path: with no pre or post spike and all traces (and the last dW)
    # exactly zero, every value this rule writes would be rewritten unchanged, so
    # return before reading the parameter rows. The history buffer is skipped only
    # while tracking is off (single write-only slot); traces reach exact zero only
    # by float32 underflow, so this is bit-for-bit the same as stepping.
    tracking = len(learning_internal_states_buffer[agent_index]) > 1
    if (pre_spike == 0.0 and post_spike == 0.0 and pre_trace == 0.0 and post_trace == 0.0
            and dW == 0.0 and not tracking):
        return

    # =========================
    # ---- Synapse Params -----
    # =========================
    weight = synapse_params[agent_index][0]
    synaptic_delay = synapse_params[agent_index][1]

    # =========================
    # ---- Learning Params ----
    # =========================
    tau_pre_stdp  = learning_params[agent_index][1]
    tau_post_stdp = learning_params[agent_index][2]
    a_exp_pre     = learning_params[agent_index][3]
    a_exp_post    = learning_params[agent_index][4]

    wmin = learning_params[agent_index][6]
    wmax = learning_params[agent_index][7]

    # =========================
    # ---- Memristor Params ---
    # =========================
    # Device parameters come from the learning-rule config (component_base_config.yaml,
    # overridable per run). Indices follow the key order of that YAML block.
    mu_write    = learning_params[agent_index][8]
    sigma_write = learning_params[agent_index][9]
    # mu_read / sigma_read (idx 10, 11) are used at read time in single_exp.py
    Gmin        = learning_params[agent_index][12]
    Gmax        = learning_params[agent_index][13]

    step_fraction = 1.0
    alpha = 1.0

    pulse_V = 1.0
    pulse_t = 100e-9
    read_V  = 0.2
    read_t  = 50e-9

    # =========================
    # ---- Internal States ----
    # =========================

    # =========================
    # ---- STDP ---------------
    # =========================
    pre_trace  = pre_trace  * (1.0 - dt / tau_pre_stdp)  + pre_spike  * a_exp_pre
    post_trace = post_trace * (1.0 - dt / tau_post_stdp) + post_spike * a_exp_post

    dW = pre_trace * post_spike - post_trace * pre_spike

    # =========================
    # ---- Weight → Conductance
    # =========================
    # Linear mapping
    G = Gmin + (weight - wmin) * (Gmax - Gmin) / (wmax - wmin)

    # Target weight
    weight_target = clamp(weight + dW, wmin, wmax)

    G_target = Gmin + (weight_target - wmin) * (Gmax - Gmin) / (wmax - wmin)

    # =========================
    # ---- Deterministic Update
    # =========================
    if (pre_spike ==1 or post_spike == 1) and dW != 0.0:
        delta_det = step_fraction * (G_target - G)

        if delta_det > 0.0:
            gamma = (1.0 - (G - Gmin) / (Gmax - Gmin)) ** alpha
        else:
            gamma = ((G - Gmin) / (Gmax - Gmin)) ** alpha

        delta_det = delta_det * gamma

        # =========================
        # ---- Gaussian Noise -----
        # =========================
        randn_write = rand_normal(tick, agent_index, 1)

        eps_write = mu_write + sigma_write * randn_write

        delta_G = delta_det + eps_write

        # =========================
        # ---- Apply + Clip -------
        # =========================
        G_new = clamp(G + delta_G, Gmin, Gmax)

        # Read noise is NOT applied here: it is applied per read, at spike
        # transmission, in synapse/single_exp.py. The stored state is the noiseless
        # (write-noisy) conductance.
        # =========================
        # ---- Conductance → Weight
        # =========================
        weight_new = wmin + (G_new - Gmin) * (wmax - wmin) / (Gmax - Gmin)

        weight_new = clamp(weight_new, wmin, wmax)
    else:
        weight_new = weight

    synapse_params[agent_index][0] = weight_new

    # =========================
    # ---- Energy Calculation --
    # =========================
    # G_avg = 0.5 * (G + G_new) * 1e-6
    # I_write = pulse_V * G_avg
    # E_write = pulse_V * I_write * pulse_t

    # I_read = read_V * (G_new * 1e-6)
    # E_read = read_V * I_read * read_t

    # internal_states[agent_index][4] += E_write
    # internal_states[agent_index][5] += E_read

    # =========================
    # ---- Update Learning ----
    # =========================
    learning_internal_states[agent_index][0] = pre_trace
    learning_internal_states[agent_index][1] = post_trace
    learning_internal_states[agent_index][2] = dW

    buffer_idx = t_current % len(learning_internal_states_buffer[agent_index])
    learning_internal_states_buffer[agent_index][buffer_idx][0] = pre_trace
    learning_internal_states_buffer[agent_index][buffer_idx][1] = post_trace
    learning_internal_states_buffer[agent_index][buffer_idx][2] = dW

    # Learning state (pre_trace, post_trace, dW) is tracked exclusively
    # in learning_internal_states_buffer above — no need to duplicate
    # into internal_states_buffer or internal_states.