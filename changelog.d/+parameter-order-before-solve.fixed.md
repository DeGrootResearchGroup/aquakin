A plant whose units were added out of their flow order numbered its pump-flow
and kLa parameters differently before its first solve than after it, so a
parameter vector built by position before solving set the wrong values. The
order read before a solve is now the solve's, and a DO or dosing controller a
unit implies is part of it from the start.
