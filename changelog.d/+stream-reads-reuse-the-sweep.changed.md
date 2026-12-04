Reading a stream from a solution (`plant.stream`) no longer resolves the whole
plant again on each call to find out whether the stream carries an
indicator-organism density: that density now comes from the one cached
reconstruction of every stream. Evaluating a BSM2 plant, which reads seventeen
streams and solves the digester's pH in each resolve, takes about 23 s instead
of 150 s on held states.
