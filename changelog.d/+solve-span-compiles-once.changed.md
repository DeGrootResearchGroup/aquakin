A `BatchReactor` or `BiofilmReactor` compiles its solve once for all time
spans: a solve to a new end time (or from a new start time) reuses the
compiled program instead of compiling another, which took about a second for
a small model. Repeated `fisher_information` calls and design studies whose
designs end at different times, and sweeps over the solve duration, no longer
pay a compile per end time. The results are unchanged.
