"""Share BrainStim SSVEP target settings with an offline analysis.

Run this example with numpy and sstim==0.5.1 (Python 3.10+). It checks a
round trip without a display, EEG recording or PsychoPy installation.
"""

from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import sstim
from rdflib import RDFS, Graph, Literal, Namespace

STIM = Namespace(sstim.TERM_NAMESPACE + "#")
EX = Namespace(sstim.TERM_NAMESPACE + "/exposure#")
VOCAB = Namespace(sstim.TERM_NAMESPACE + "/vocab#")


def check_layout(graph):
    report = sstim.validate(graph, profile="full", version="0.22.0")
    if not report.ok:
        raise ValueError(str(report))


def save_targets(path, base, labels, freqs, phases, stim_time):
    """Save the sinusoidal targets used by SSVEP.config_color before a run."""
    layout = sstim.Stimulus(base, label="BrainStim SSVEP targets")
    cycles = {}
    for label, hz, phase in zip(labels, freqs, phases, strict=True):
        if not isinstance(label, str) or not label.strip() or label in cycles:
            raise ValueError("Give each target a distinct, nonempty string label")
        if not np.isfinite(phase) or hz <= 0:
            raise ValueError(f"Invalid phase or frequency for {label}")
        # sinusoidal_sample adds pi * phase. SSTIM stores fractions of a cycle.
        cycles[label] = Decimal(str((float(phase) % 2) / 2))
        layout.channel(
            label,
            signal=layout.signal(hz=hz, shape="sine"),
            seconds=stim_time,
            modality="visual",
            medium="visual-light",
            placement="eyes",
            parameter="luminance",
            mechanism="direct-presentation",
        )

    graph = layout.graph()
    for channel in graph.objects(None, STIM.hasStimulusChannel):
        name = str(graph.value(channel, RDFS.label))
        graph.add((channel, EX.hasInitialPhase, Literal(cycles[name])))
    check_layout(graph)
    with Path(path).open("x", encoding="utf-8") as output:
        output.write(graph.serialize(format="turtle"))


def load_targets(path, labels):
    """Return frequencies (Hz) and phases (units of pi) in event label order."""
    graph = Graph().parse(data=Path(path).read_bytes(), format="turtle")
    check_layout(graph)

    def one(subject, predicate):
        values = list(graph.objects(subject, predicate))
        if len(values) != 1:
            raise ValueError(f"Expected one {predicate} on {subject}")
        return values[0]

    layouts = set(graph.subjects(STIM.hasStimulusChannel))
    if len(layouts) != 1:
        raise ValueError("Expected one target layout per file")
    targets = {}
    for channel in graph.objects(layouts.pop(), STIM.hasStimulusChannel):
        name = str(one(channel, RDFS.label))
        rendering = one(channel, STIM.hasSignalRendering)
        signal = one(rendering, STIM.rendersSignal)
        hz = one(signal, STIM.hzMin)
        if (
            name in targets
            or one(channel, EX.perceivedModality) != EX.modalityVisual
            or one(rendering, STIM.rendersOntoParameter) != VOCAB.paramLuminance
            or one(rendering, STIM.hasRenderingMechanism)
            != VOCAB.mechanismDirectPresentation
            or one(signal, STIM.hasSignalShape) != VOCAB.shapeSine
            or float(hz) <= 0
            or hz.toPython() != one(signal, STIM.hzMax).toPython()
        ):
            raise ValueError(f"Expected a unique, fixed-rate sinusoidal target: {name}")
        targets[name] = (float(hz), 2 * float(one(channel, EX.hasInitialPhase)))

    # RDF statements have no row order. Never sort frequencies to infer labels.
    if not targets or len(labels) != len(targets) or set(labels) != set(targets):
        raise ValueError("Event labels must match all target labels exactly once")
    rates, offsets = np.array([targets[label] for label in labels]).T
    return rates, offsets


if __name__ == "__main__":
    # The 4 x 5 grid in stim_demo.py, read back in reverse event order.
    indices = np.arange(20)
    labels = [str(i + 1) for i in indices]
    freqs = 8 + 0.4 * indices
    phases = (0.35 * indices) % 2
    with TemporaryDirectory() as folder:
        path = Path(folder) / "targets.ttl"
        save_targets(path, "https://example.org/grid/", labels, freqs, phases, 2)
        rates, offsets = load_targets(path, labels[::-1])
        np.testing.assert_allclose(rates, freqs[::-1])
        np.testing.assert_allclose(offsets, phases[::-1])
        print("Recovered all 20 frequency and phase pairs in event order.")
