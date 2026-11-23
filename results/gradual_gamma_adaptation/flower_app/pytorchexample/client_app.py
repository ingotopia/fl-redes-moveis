"""Actual Flower ClientApp for sequential, three-station incremental training."""
import numpy as np
from flwr.clientapp import ClientApp
from flwr.common import Context, Message, MetricRecord, RecordDict, ArrayRecord
from pytorchexample.phase14b_common import build_model, load_local_window

app = ClientApp()


def get_data_and_model(msg: Message, context: Context):
    cfg = context.run_config
    node = context.node_config
    partition = int(node['partition-id'])
    if int(node['num-partitions']) != 3:
        raise AssertionError('Phase 14b requires exactly three SuperNodes.')
    X, y = load_local_window(str(cfg['phase14b-data-root']), int(cfg['phase14b-seed']),
                              int(cfg['phase14b-window']), partition)
    model = build_model(str(cfg['model']).lower())
    model.set_parameters(msg.content['arrays'].to_numpy_ndarrays())
    return X, y, model, partition


@app.train()
def train(msg: Message, context: Context):
    X, y, model, partition = get_data_and_model(msg, context)
    cfg = context.run_config
    model.fit_local(
        X, y,
        epochs=int(msg.content['config']['local-epochs']),
        batch_size=int(cfg['batch-size']),
        learning_rate=float(msg.content['config']['learning-rate']),
        gradient_clip=float(cfg['gradient-clip']),
        seed=int(cfg['train-seed']) + int(cfg['phase14b-window']) * 100 + partition,
    )
    reply = RecordDict({
        'arrays': ArrayRecord(numpy_ndarrays=model.get_parameters()),
        'metrics': MetricRecord({'num-examples': int(len(y))}),
    })
    return Message(content=reply, reply_to=msg)


@app.evaluate()
def evaluate(msg: Message, context: Context):
    X, y, model, _ = get_data_and_model(msg, context)
    err = np.asarray(model.predict_counts(X), dtype=float) - y
    # Diagnostic on already-observed update data, NEVER future validation.
    reply = RecordDict({'metrics': MetricRecord({
        'num-examples': int(len(y)),
        'post-update-training-mae': float(np.abs(err).mean()),
        'post-update-training-mse': float(np.square(err).mean()),
    })})
    return Message(content=reply, reply_to=msg)
