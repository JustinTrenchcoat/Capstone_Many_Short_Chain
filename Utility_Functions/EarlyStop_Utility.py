"""
Very naive try for early stop mechanism. The intuition is from the observation of nested r-hat 
showing an F distribution when chains transitioned near stationary. This version will
only test if the hypothesis is useful, but not really stop the warmup process
since I have yet no idea how to stop, freeze kernel and use it to sample stuff.
"""

def kernel_setup(warmup_length,
                 num_total_chains, num_super_chains,
                 naive,initialize_fn, randomKey,
                 target_log_prob_fn,init_step_size):
    key, init_key = random.split(randomKey)
    
    if naive:
      initial_position = initialize_fn((num_total_chains,), init_key)
    else:
        num_sub_chains = num_total_chains//num_super_chains
        initial_position_super = initialize_fn((num_super_chains,), init_key)
        initial_position = jnp.repeat(initial_position_super,num_sub_chains,axis=0)

    warmup = blackjax.chees_adaptation(
        target_log_prob_fn,num_chains=num_total_chains,
        target_acceptance_rate=0.75)
    optimizer = optax.adam(learning_rate=0.001)
    key_warmup, key_sample = random.split(key)
    (last_states, parameters), _= warmup.run(
        key_warmup,
        initial_position,
        init_step_size,
        optimizer,
        warmup_length
        )
    sample_keys = random.split(key_sample, num_total_chains)
    kernel = blackjax.dhmc(target_log_prob_fn, **parameters).step
    return kernel, sample_keys, last_states


def _reduce_variance_interval(x, axis=None, biased=True, keepdims=False):
    # ddof=0 is biased variance (N), ddof=1 is unbiased variance (N-1)
    ddof = 0 if biased else 1
    return jnp.var(x, axis=axis, ddof=ddof, keepdims=keepdims)


def nested_rhat_constrained(result_state, num_super_chains):
     # since we use only N=1, W_k is reduced to 0
    num_sub_chains = result_state.shape[0] // num_super_chains
    num_dimensions = result_state.shape[1]

    chain_states = result_state.reshape(1, -1, num_sub_chains, num_dimensions)
    # chain_states.shape = (1,16,128,2), so it is (N,K,M,D).
    # f_bar 1*k, mean_subchain.shape =(1,16,2), (N,K,D)
    mean_subchain = jnp.mean(chain_states, axis=2)

    variance_chain = _reduce_variance_interval(chain_states, axis=2, biased=False)
    W = jnp.mean(variance_chain, axis=1)
    B = _reduce_variance_interval(mean_subchain, axis=1, biased=False) # variance of between super chain

    r_hat = jnp.sqrt(1+B/W)
    return r_hat, B, W


def mse_calculation(result, mean_benchmark,
                    var_benchmark, mse_list):
    mc_mean = result.mean(axis=0)
    squared_error = (mc_mean - mean_benchmark)**2
    factor = 1/var_benchmark
    factored_sq_err = factor*squared_error
    mse = (factored_sq_err).mean()
    mse_list.append(mse)
    return mse_list, factored_sq_err

def f_distribution_gof(B_nu, W_nu, num_super_chains, num_sub_chains, alpha=0.05):
    """
    KS test of the dimension-wise nested F-statistics against
    F(K-1, K(M-1)).

    F_d = M * B_nu_d / W_nu_d

    If any F-statistic is non-finite, the test is considered failed.
    """

    B_nu = np.asarray(B_nu).reshape(-1)
    W_nu = np.asarray(W_nu).reshape(-1)

    K = num_super_chains
    M = num_sub_chains

    df1 = K - 1
    df2 = K * (M - 1)

    F_stat = M * (B_nu / W_nu)

    # Reject the diagnostic test if any dimension is invalid.
    if not np.all(np.isfinite(F_stat)):
        return {
            "F_stat": F_stat,
            "KS_statistic": np.nan,
            "pvalue": np.nan,
            "pass": False,
            "df1": df1,
            "df2": df2,
            "n_dimensions": len(F_stat),
            "n_invalid": int(np.sum(~np.isfinite(F_stat))),
        }

    reference_distribution = stats.f(df1, df2)

    ks_result = stats.kstest(
        F_stat,
        reference_distribution.cdf
    )

    return {
        "F_stat": F_stat,
        "KS_statistic": ks_result.statistic,
        "pvalue": ks_result.pvalue,
        "pass": bool(ks_result.pvalue >= alpha),
        "df1": df1,
        "df2": df2,
        "n_dimensions": len(F_stat),
        "n_invalid": 0,
    }


def simulation(warmup_length,num_total_chains, num_super_chains,
               naive,initialize_fn, randomKeys,
               target_log_prob_fn,init_step_size,
               repitition,R_hat_list,MSE_list,
               true_mean,true_var, F_GOF_list):
    result_mse = []
    num_sub_chains = num_total_chains // num_super_chains
    for sim in range(repitition):
        kernel, sample_keys, last_states = kernel_setup(warmup_length,
                                                        num_total_chains, num_super_chains,
                                                        naive,initialize_fn, randomKeys[sim],
                                                        target_log_prob_fn,init_step_size)
        sample_states, info = jax.vmap(kernel)(sample_keys, last_states)
        samples = sample_states.position
        dims = samples.shape[1]
        result_mse, factored_sq_err = mse_calculation(samples,true_mean,true_var,result_mse)

        rhat, B_nu, W_nu = nested_rhat_constrained(samples, num_super_chains)

        f_gof_result = f_distribution_gof(
            B_nu[0],
            W_nu[0],
            num_super_chains,
            num_sub_chains,
            alpha=0.05
        )

        for dim in range(dims):
            R_hat_list.append({
                "Warmup Length": warmup_length,
                "Iteration":sim,
                "Dimension": dim,
                "Rhat": rhat[0,dim],
                "MSE":factored_sq_err[dim],
                "B_nu":B_nu[0,dim],
                "W_nu":W_nu[0,dim]
                })
            F_GOF_list.append({
                "Warmup Length": warmup_length,
                "Iteration": sim,
                "Dimension": dim,

                "F_stat": f_gof_result["F_stat"][dim],

                "KS_statistic": f_gof_result["KS_statistic"],
                "pvalue": f_gof_result["pvalue"],
                "Pass": f_gof_result["pass"],

                "df1": f_gof_result["df1"],
                "df2": f_gof_result["df2"],
                "n_dimensions": f_gof_result["n_dimensions"],
                "n_invalid": f_gof_result["n_invalid"],

                "MSE": factored_sq_err[dim],
                "Rhat": rhat[0,dim],
                "B_nu": B_nu[0,dim],
                "W_nu": W_nu[0,dim]
            })
        del kernel, sample_keys, last_states, sample_states, info, samples, rhat, B_nu, W_nu
        gc.collect()
    mse_list = np.array(result_mse)
    mse_best = mse_list.min(axis=0)
    mse_worst = mse_list.max(axis=0)
    avg_mse = mse_list.mean(axis=0)
    MSE_list.append({"Warmup Length": warmup_length,"Avg MSE": avg_mse,
                        "Best MSE": mse_best,"Worst MSE": mse_worst})
    if naive:
        print(f"Naive initialization. Warmup Length: {warmup_length}; mean of MSE is: {avg_mse}")
    else:
        print(f"Constrained initialization. Warmup Length: {warmup_length}; mean of MSE is: {avg_mse}")
    del result_mse, mse_list
    gc.collect()
    jax.clear_caches()