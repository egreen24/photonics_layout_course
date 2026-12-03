"""Layer numbers used on our masks, as (layer, datatype) pairs."""

WG = (1, 0)  # silicon waveguides (Part 2)
DEVICE = (30, 0)  # material that remains in the nanobeam
ETCH = (31, 0)  # areas to remove around the nanobeam
METAL = (41, 0)  # coplanar waveguide metal
MARK = (50, 0)  # alignment marks
TEXT = (66, 0)  # labels
FLOORPLAN = (99, 0)  # outline of the chip or design area