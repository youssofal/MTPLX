"""One lane's share of the reference one-row affine product, as a Metal header (``AFFINE_LANE``).

Both stored-code launches include it: the stage A projection (``attn_input``) and the row-stable
product family (``qproduct``). The reference is MLX 0.32.2's one-row ``quantized_matmul``: a block
of ``32 * SPAN`` columns is split over the 32 lanes of a simdgroup, ``SPAN`` consecutive inputs a
lane, and the lanes' block terms are summed across the simdgroup at the end of the row. A row's bits
depend on the order of its floating-point operations, so these functions perform the reference's
operations in the reference's order. The code is this project's own, written from that arithmetic:

- 4 bits: a 32-bit code word holds eight codes, lowest first, and each 16-bit half of it is one
  unit of four. A code is multiplied where it sits in its half, so code ``j`` of a half carries a
  factor ``16**j``, and the input it meets is scaled by ``16**-j`` first: the product is exactly
  input x code (powers of two). A half's four products form one sum, in order, which is added to
  the lane's running dot product. The inputs are totalled four at a time in their own type (bf16
  for bf16 inputs), and each group of four is added to a float total.
- 8 bits: a word holds four byte codes; each product and each input joins its running value alone.
- A block adds ``scale * dot + total * bias`` to its output row (the code group's scale and bias).

Expressions whose rounding depends on how a multiply joins an add (a half's four products, an 8-bit
product joining the dot, the scale and bias step) are each written as one expression in that order.
First-use proofs compare every launch built on this header against MLX's one-row product on the
real operands of each shape, and a disagreement refuses the route (counted).
"""

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

AFFINE_LANE = _METAL["AFFINE_LANE"]
