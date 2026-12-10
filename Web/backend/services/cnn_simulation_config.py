from ofdm.config import OFDMConfig


def simulation_config(config, params):
    changes={key:params[key] for key in ('num_payload_symbols','cp_length','num_taps') if params.get(key) is not None}
    if not changes:return config
    values={**config.to_dict(),**changes,'allow_isi':True}
    values['payload_window_length']=values['num_payload_symbols']*values['nfft']
    return OFDMConfig.from_dict(values,strict=False)
