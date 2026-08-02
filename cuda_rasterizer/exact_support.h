/*
 * Conservative opacity-aware screen-space support shared by raster binning
 * and screen all-to-all routing.
 */

#pragma once

#include "auxiliary.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>

__forceinline__ __device__ int conservativeSupportRadius(
	const double extent,
	const int legacy_radius)
{
	// getRect's upper bound is integer-oriented.  Round the continuous
	// boundary outward, then retain one additional pixel so a fractional
	// Gaussian center cannot lose the last pixel/tile on that boundary.
	const double outward_extent = nextafter(extent, INFINITY);
	const double rounded_extent = ceil(outward_extent);
	if (!isfinite(rounded_extent) || rounded_extent >= legacy_radius)
		return legacy_radius;

	const int rounded_radius = static_cast<int>(rounded_extent);
	return min(legacy_radius, rounded_radius + 1);
}

__forceinline__ __device__ void getAnisotropicRect(
	const float2 p,
	const int radius_x,
	const int radius_y,
	uint2& rect_min,
	uint2& rect_max,
	const dim3 grid)
{
	rect_min = {
		min(grid.x, max((int)0, (int)((p.x - radius_x) / BLOCK_X))),
		min(grid.y, max((int)0, (int)((p.y - radius_y) / BLOCK_Y)))
	};
	rect_max = {
		min(grid.x, max((int)0, (int)((p.x + radius_x + BLOCK_X - 1) / BLOCK_X))),
		min(grid.y, max((int)0, (int)((p.y + radius_y + BLOCK_Y - 1) / BLOCK_Y)))
	};
}

__forceinline__ __device__ bool getOpacityAwareSupportRadii(
	const int legacy_radius,
	const float4 conic_opacity,
	int2& support_radii,
	float* outward_q_safe = nullptr)
{
	const float A = conic_opacity.x;
	const float B = conic_opacity.y;
	const float C = conic_opacity.z;
	const float opacity = conic_opacity.w;
	const double detQ =
		static_cast<double>(A) * static_cast<double>(C) -
		static_cast<double>(B) * static_cast<double>(B);

	// Only a finite positive-definite conic is eligible for support culling.
	// Any malformed value takes the byte-for-byte legacy binning geometry.
	if (!isfinite(A) || !isfinite(B) || !isfinite(C) ||
		!isfinite(opacity) || !isfinite(detQ) ||
		!(A > 0.0f) || !(C > 0.0f) || !(detQ > 0.0f))
	{
		support_radii = {legacy_radius, legacy_radius};
		if (outward_q_safe != nullptr)
			*outward_q_safe = INFINITY;
		return true;
	}

	constexpr float alpha_threshold = 1.0f / 255.0f;
	if (opacity < alpha_threshold)
	{
		support_radii = {0, 0};
		if (outward_q_safe != nullptr)
			*outward_q_safe = -INFINITY;
		return false;
	}

	// alpha = opacity * exp(-q / 2) can reach the renderer's exact
	// 1/255 acceptance boundary only for q <= q_threshold.  Deliberately do
	// not clamp q_threshold to the legacy three-sigma value of 9.
	const double q_threshold =
		2.0 * log(255.0 * static_cast<double>(opacity));
	// Keep a factor-of-two alpha guard exclusively inside the culling AABB.
	// q_threshold itself remains the exact 1/255 boundary above; adding 2ln2
	// retains every point down to alpha=1/510 before accounting for the float
	// quadratic-form error below.
	constexpr double q_guard = 1.3862943611198906188344642429163531;

	// CUDA render evaluates the conic power in float.  Bound its absolute
	// roundoff by gamma(16) * M, where M is the same quadratic form with
	// absolute-valued terms.  For a 2x2 PD conic, q/M is bounded below by
	// (sqrt(A*C)-abs(B))/(sqrt(A*C)+abs(B)).  Express that ratio through detQ
	// to avoid another cancellation.  If the relative error bound reaches one,
	// no finite support cut is provably safe, so fail open to the legacy AABB.
	constexpr double float_unit_roundoff = 5.9604644775390625e-8;
	constexpr double gamma16 =
		(16.0 * float_unit_roundoff) /
		(1.0 - 16.0 * float_unit_roundoff);
	const double sqrt_ac = sqrt(
		static_cast<double>(A) * static_cast<double>(C));
	const double correlation_denominator = sqrt_ac + fabs(static_cast<double>(B));
	const double q_over_m_lower_bound = detQ /
		(correlation_denominator * correlation_denominator);
	const double relative_q_error_bound = gamma16 / q_over_m_lower_bound;
	if (!isfinite(sqrt_ac) || !isfinite(correlation_denominator) ||
		!isfinite(q_over_m_lower_bound) || !(q_over_m_lower_bound > 0.0) ||
		!isfinite(relative_q_error_bound) ||
		!(relative_q_error_bound < 1.0))
	{
		support_radii = {legacy_radius, legacy_radius};
		if (outward_q_safe != nullptr)
			*outward_q_safe = INFINITY;
		return true;
	}

	const double guarded_q_threshold =
		(q_threshold + q_guard) / (1.0 - relative_q_error_bound);
	const double extent_x_sq =
		guarded_q_threshold * static_cast<double>(C) / detQ;
	const double extent_y_sq =
		guarded_q_threshold * static_cast<double>(A) / detQ;
	if (!isfinite(q_threshold) || !(q_threshold >= 0.0f) ||
		!isfinite(guarded_q_threshold) || !(guarded_q_threshold >= 0.0) ||
		!isfinite(extent_x_sq) || !isfinite(extent_y_sq) ||
		!(extent_x_sq >= 0.0) || !(extent_y_sq >= 0.0))
	{
		support_radii = {legacy_radius, legacy_radius};
		if (outward_q_safe != nullptr)
			*outward_q_safe = INFINITY;
		return true;
	}

	const double extent_x = sqrt(extent_x_sq);
	const double extent_y = sqrt(extent_y_sq);
	if (!isfinite(extent_x) || !isfinite(extent_y))
	{
		support_radii = {legacy_radius, legacy_radius};
		if (outward_q_safe != nullptr)
			*outward_q_safe = INFINITY;
		return true;
	}

	support_radii = {
		conservativeSupportRadius(extent_x, legacy_radius),
		conservativeSupportRadius(extent_y, legacy_radius)
	};
	if (outward_q_safe != nullptr)
	{
		// Cache a float threshold because GeometryState is bandwidth-sensitive.
		// Move one representable value toward +inf unconditionally, so the
		// cached value can never round inward relative to guarded_q_threshold.
		const float q_safe_float = static_cast<float>(guarded_q_threshold);
		*outward_q_safe = isfinite(q_safe_float)
			? nextafterf(q_safe_float, INFINITY)
			: INFINITY;
	}
	return true;
}

constexpr int OPACITY_SUPPORT_OCTAGON_DIRECTIONS = 2;
constexpr int OPACITY_SUPPORT_POLYTOPE_DIRECTIONS = 6;

__forceinline__ __device__ void getOpacitySupportPolytopeDirection(
	const int direction,
	int& ux,
	int& uy)
{
	// Axis-aligned strips are already supplied by the opacity-aware AABB.  The
	// first two directions form an octagon; all six form the 16-sided polytope.
	switch (direction)
	{
	case 0: ux = 1; uy = 1; break;
	case 1: ux = 1; uy = -1; break;
	case 2: ux = 2; uy = 1; break;
	case 3: ux = 2; uy = -1; break;
	case 4: ux = 1; uy = 2; break;
	default: ux = 1; uy = -2; break;
	}
}

template <int NUM_DIRECTIONS>
__forceinline__ __device__ void setOpacitySupportPolytopeFailOpen(
	int2* projection_bounds)
{
#pragma unroll
	for (int direction = 0; direction < NUM_DIRECTIONS; direction++)
		projection_bounds[direction] = {INT_MIN, INT_MAX};
}

// Cache inclusive integer bounds for u dot pixel for every non-axis strip.
// The guarded ellipse is d^T Q d <= q_safe, d=mean-pixel, and therefore
// |u^T d| <= sqrt(q_safe * u^T Q^{-1} u).  Every floating operation used to
// construct the continuous interval is rounded outward before floor/ceil.
// Any value which cannot be bounded safely makes the entire Gaussian fail open
// to its established opacity-aware AABB.
template <int NUM_DIRECTIONS>
__forceinline__ __device__ bool cacheOpacitySupportPolytopeProjectionBounds(
	const float2 point_xy,
	const float4 conic_opacity,
	const float outward_q_safe,
	int2* projection_bounds)
{
	static_assert(
		NUM_DIRECTIONS == OPACITY_SUPPORT_OCTAGON_DIRECTIONS ||
		NUM_DIRECTIONS == OPACITY_SUPPORT_POLYTOPE_DIRECTIONS,
		"unsupported opacity-support polytope");
	setOpacitySupportPolytopeFailOpen<NUM_DIRECTIONS>(projection_bounds);

	if (!isfinite(outward_q_safe) || !(outward_q_safe >= 0.0f))
		return false;

	const double A = static_cast<double>(conic_opacity.x);
	const double B = static_cast<double>(conic_opacity.y);
	const double C = static_cast<double>(conic_opacity.z);
	const double product_ac = A * C;
	const double product_bb = B * B;
	const double det = product_ac - product_bb;
	if (!isfinite(A) || !isfinite(B) || !isfinite(C) ||
		!isfinite(product_ac) || !isfinite(product_bb) || !isfinite(det) ||
		!(A > 0.0) || !(C > 0.0) || !(det > 0.0))
		return false;

	constexpr double double_unit_roundoff =
		1.1102230246251565404236316680908203125e-16;
	constexpr double gamma64 =
		(64.0 * double_unit_roundoff) /
		(1.0 - 64.0 * double_unit_roundoff);
	const double det_margin =
		gamma64 * (fabs(product_ac) + fabs(product_bb));
	const double det_lower = nextafter(det - det_margin, -INFINITY);
	const double q_safe = static_cast<double>(outward_q_safe);
	if (!isfinite(det_lower) || !(det_lower > 0.0) ||
		!isfinite(q_safe) || !(q_safe >= 0.0))
		return false;

	int2 candidate_bounds[NUM_DIRECTIONS];
#pragma unroll
	for (int direction = 0; direction < NUM_DIRECTIONS; direction++)
	{
		int ux, uy;
		getOpacitySupportPolytopeDirection(direction, ux, uy);
		const double ux_double = static_cast<double>(ux);
		const double uy_double = static_cast<double>(uy);

		// u^T Q^{-1} u has numerator
		// C*ux^2 - 2*B*ux*uy + A*uy^2.  Bound cancellation outward.
		const double term_c = C * ux_double * ux_double;
		const double term_b = -2.0 * B * ux_double * uy_double;
		const double term_a = A * uy_double * uy_double;
		const double numerator = (term_c + term_b) + term_a;
		const double numerator_magnitude =
			fabs(term_c) + fabs(term_b) + fabs(term_a);
		const double numerator_upper = nextafter(
			numerator + gamma64 * numerator_magnitude, INFINITY);
		if (!isfinite(numerator_upper) || !(numerator_upper > 0.0))
			return false;

		// One outward ULP after each positive operation is sufficient to make
		// this chain an upper bound under round-to-nearest double arithmetic.
		const double scaled_numerator = nextafter(
			q_safe * numerator_upper, INFINITY);
		const double extent_squared = nextafter(
			scaled_numerator / det_lower, INFINITY);
		const double extent = nextafter(sqrt(extent_squared), INFINITY);
		if (!isfinite(scaled_numerator) || !isfinite(extent_squared) ||
			!(extent_squared >= 0.0) || !isfinite(extent))
			return false;

		const double center_x =
			ux_double * static_cast<double>(point_xy.x);
		const double center_y =
			uy_double * static_cast<double>(point_xy.y);
		const double center = center_x + center_y;
		const double center_margin = gamma64 *
			(fabs(center_x) + fabs(center_y));
		const double center_lower = nextafter(
			center - center_margin, -INFINITY);
		const double center_upper = nextafter(
			center + center_margin, INFINITY);
		const double continuous_lower = nextafter(
			center_lower - extent, -INFINITY);
		const double continuous_upper = nextafter(
			center_upper + extent, INFINITY);
		const double integer_lower = floor(continuous_lower);
		const double integer_upper = ceil(continuous_upper);
		if (!isfinite(center) || !isfinite(continuous_lower) ||
			!isfinite(continuous_upper) || !isfinite(integer_lower) ||
			!isfinite(integer_upper) ||
			integer_lower < static_cast<double>(INT_MIN) ||
			integer_upper > static_cast<double>(INT_MAX) ||
			integer_upper < integer_lower)
			return false;

		candidate_bounds[direction] = {
			static_cast<int>(integer_lower),
			static_cast<int>(integer_upper)};
	}

#pragma unroll
	for (int direction = 0; direction < NUM_DIRECTIONS; direction++)
		projection_bounds[direction] = candidate_bounds[direction];
	return true;
}

// The hot count/emit predicate contains only integer tile projection bounds
// and interval comparisons.  Bounds are inclusive; strict disjointness alone
// is allowed to remove a tile.
template <int NUM_DIRECTIONS>
__forceinline__ __device__ bool tileMayIntersectOpacitySupportPolytope(
	const int2* projection_bounds,
	const int tile_x,
	const int tile_y,
	const int width,
	const int height)
{
	static_assert(
		NUM_DIRECTIONS == OPACITY_SUPPORT_OCTAGON_DIRECTIONS ||
		NUM_DIRECTIONS == OPACITY_SUPPORT_POLYTOPE_DIRECTIONS,
		"unsupported opacity-support polytope");
	if (projection_bounds == nullptr)
		return true;

	// INT_MIN/INT_MAX is the explicit per-Gaussian uncertainty sentinel.  Test
	// it before constructing tile projections: on very large images an int64
	// projection can lie outside the sentinel's int32 interval, which must not
	// turn fail-open state into a false rejection.
#pragma unroll
	for (int direction = 0; direction < NUM_DIRECTIONS; direction++)
	{
		const int2 bounds = projection_bounds[direction];
		if (bounds.x == INT_MIN && bounds.y == INT_MAX)
			return true;
	}

	// renderCUDA converts integer pixel coordinates to float before evaluating
	// the conic.  Every integer through 2^24 is exactly representable; beyond
	// that point an integer strip predicate no longer describes the renderer's
	// rounded pixf.  This scale is far above production images, so conservatively
	// retain the established AABB rather than reason across the mismatch.
	constexpr int64_t max_exact_float_integer = int64_t{1} << 24;
	if (width <= 0 || height <= 0 ||
		static_cast<int64_t>(width) - 1 > max_exact_float_integer ||
		static_cast<int64_t>(height) - 1 > max_exact_float_integer)
		return true;

	const int64_t pixel_x_min = static_cast<int64_t>(tile_x) * BLOCK_X;
	const int64_t pixel_y_min = static_cast<int64_t>(tile_y) * BLOCK_Y;
	const int64_t pixel_x_max = min(
		static_cast<int64_t>(width) - 1,
		pixel_x_min + BLOCK_X - 1);
	const int64_t pixel_y_max = min(
		static_cast<int64_t>(height) - 1,
		pixel_y_min + BLOCK_Y - 1);
	if (pixel_x_max < pixel_x_min || pixel_y_max < pixel_y_min)
		return false;

#pragma unroll
	for (int direction = 0; direction < NUM_DIRECTIONS; direction++)
	{
		int ux, uy;
		getOpacitySupportPolytopeDirection(direction, ux, uy);
		const int64_t x_for_min = ux >= 0 ? pixel_x_min : pixel_x_max;
		const int64_t x_for_max = ux >= 0 ? pixel_x_max : pixel_x_min;
		const int64_t y_for_min = uy >= 0 ? pixel_y_min : pixel_y_max;
		const int64_t y_for_max = uy >= 0 ? pixel_y_max : pixel_y_min;
		const int64_t tile_projection_min =
			static_cast<int64_t>(ux) * x_for_min +
			static_cast<int64_t>(uy) * y_for_min;
		const int64_t tile_projection_max =
			static_cast<int64_t>(ux) * x_for_max +
			static_cast<int64_t>(uy) * y_for_max;
		// Cached bounds are int32.  If a tile's projection cannot be expressed
		// in that same domain, this strip provides no safe culling proof.
		if (tile_projection_min < static_cast<int64_t>(INT_MIN) ||
			tile_projection_max > static_cast<int64_t>(INT_MAX))
			return true;
		const int2 bounds = projection_bounds[direction];
		if (tile_projection_max < static_cast<int64_t>(bounds.x) ||
			tile_projection_min > static_cast<int64_t>(bounds.y))
			return false;
	}
	return true;
}

__forceinline__ __device__ bool cacheOpacitySupportPolytopeProjectionBounds(
	const int direction_count,
	const float2 point_xy,
	const float4 conic_opacity,
	const float outward_q_safe,
	int2* projection_bounds)
{
	if (direction_count == OPACITY_SUPPORT_POLYTOPE_DIRECTIONS)
		return cacheOpacitySupportPolytopeProjectionBounds<
			OPACITY_SUPPORT_POLYTOPE_DIRECTIONS>(
				point_xy,
				conic_opacity,
				outward_q_safe,
				projection_bounds);
	if (direction_count == OPACITY_SUPPORT_OCTAGON_DIRECTIONS)
		return cacheOpacitySupportPolytopeProjectionBounds<
			OPACITY_SUPPORT_OCTAGON_DIRECTIONS>(
				point_xy,
				conic_opacity,
				outward_q_safe,
				projection_bounds);
	return direction_count == 0;
}

__forceinline__ __device__ bool tileMayIntersectOpacitySupportPolytope(
	const int2* projection_bounds,
	const int direction_count,
	const int tile_x,
	const int tile_y,
	const int width,
	const int height)
{
	if (direction_count == OPACITY_SUPPORT_POLYTOPE_DIRECTIONS)
		return tileMayIntersectOpacitySupportPolytope<
			OPACITY_SUPPORT_POLYTOPE_DIRECTIONS>(
				projection_bounds, tile_x, tile_y, width, height);
	if (direction_count == OPACITY_SUPPORT_OCTAGON_DIRECTIONS)
		return tileMayIntersectOpacitySupportPolytope<
			OPACITY_SUPPORT_OCTAGON_DIRECTIONS>(
				projection_bounds, tile_x, tile_y, width, height);
	return direction_count == 0;
}

__forceinline__ __device__ double conservativeQuadraticValueLowerBound(
	const double A,
	const double B,
	const double C,
	const double dx,
	const double dy)
{
	const double term_a = A * dx * dx;
	const double term_b = 2.0 * B * dx * dy;
	const double term_c = C * dy * dy;
	const double value = (term_a + term_b) + term_c;
	const double magnitude =
		fabs(term_a) + fabs(term_b) + fabs(term_c);
	if (!isfinite(value) || !isfinite(magnitude))
		return -INFINITY;

	// The edge stationary point itself contains one division.  A deliberately
	// loose gamma(256) allowance covers that rounding plus the quadratic-form
	// evaluation.  Bias the final value one more double ULP downward: this
	// helper is allowed to keep an extra tile, never to overestimate its min-q.
	constexpr double double_unit_roundoff =
		1.1102230246251565404236316680908203125e-16;
	constexpr double gamma256 =
		(256.0 * double_unit_roundoff) /
		(1.0 - 256.0 * double_unit_roundoff);
	return nextafter(value - gamma256 * magnitude, -INFINITY);
}

__forceinline__ __device__ double clampToClosedInterval(
	const double value,
	const double lower,
	const double upper)
{
	return fmin(upper, fmax(lower, value));
}

// Return true unless it is proven that the Gaussian's guarded support misses
// every valid pixel in this tile.  The minimization is over the continuous
// rectangle containing the tile's integer pixel centers, hence its minimum is
// no larger than the discrete-pixel minimum used by the renderer.
__forceinline__ __device__ bool tileMayIntersectOpacitySupport(
	const float2 point_xy,
	const float4 conic_opacity,
	const float outward_q_safe,
	const int tile_x,
	const int tile_y,
	const int width,
	const int height)
{
	if (!isfinite(outward_q_safe))
		return true;

	const int pixel_x_min = tile_x * BLOCK_X;
	const int pixel_y_min = tile_y * BLOCK_Y;
	const int pixel_x_max = min(width - 1, pixel_x_min + BLOCK_X - 1);
	const int pixel_y_max = min(height - 1, pixel_y_min + BLOCK_Y - 1);
	if (pixel_x_max < pixel_x_min || pixel_y_max < pixel_y_min)
		return false;

	// Match the renderer's integer-to-float pixel conversion before promoting
	// to double.  With d = mean - pixel, these are closed interval bounds.
	const double dx_min = static_cast<double>(point_xy.x) -
		static_cast<double>(static_cast<float>(pixel_x_max));
	const double dx_max = static_cast<double>(point_xy.x) -
		static_cast<double>(static_cast<float>(pixel_x_min));
	const double dy_min = static_cast<double>(point_xy.y) -
		static_cast<double>(static_cast<float>(pixel_y_max));
	const double dy_max = static_cast<double>(point_xy.y) -
		static_cast<double>(static_cast<float>(pixel_y_min));

	// The unconstrained positive-definite minimum is the Gaussian center.
	if (dx_min <= 0.0 && 0.0 <= dx_max &&
		dy_min <= 0.0 && 0.0 <= dy_max)
		return true;

	const double A = static_cast<double>(conic_opacity.x);
	const double B = static_cast<double>(conic_opacity.y);
	const double C = static_cast<double>(conic_opacity.z);
	if (!isfinite(A) || !isfinite(B) || !isfinite(C) ||
		!(A > 0.0) || !(C > 0.0))
		return true;

	double min_lower = INFINITY;
#define UPDATE_MIN_Q_LOWER(DX, DY) \
	min_lower = fmin(min_lower, conservativeQuadraticValueLowerBound( \
		A, B, C, (DX), (DY)))

	// Explicit corners, followed by the constrained stationary point on each
	// of the four edges.  Clamping includes the edge endpoints as a redundant
	// safety check for a stationary point numerically adjacent to a corner.
	UPDATE_MIN_Q_LOWER(dx_min, dy_min);
	UPDATE_MIN_Q_LOWER(dx_min, dy_max);
	UPDATE_MIN_Q_LOWER(dx_max, dy_min);
	UPDATE_MIN_Q_LOWER(dx_max, dy_max);
	UPDATE_MIN_Q_LOWER(
		dx_min,
		clampToClosedInterval(-B * dx_min / C, dy_min, dy_max));
	UPDATE_MIN_Q_LOWER(
		dx_max,
		clampToClosedInterval(-B * dx_max / C, dy_min, dy_max));
	UPDATE_MIN_Q_LOWER(
		clampToClosedInterval(-B * dy_min / A, dx_min, dx_max),
		dy_min);
	UPDATE_MIN_Q_LOWER(
		clampToClosedInterval(-B * dy_max / A, dx_min, dx_max),
		dy_max);
#undef UPDATE_MIN_Q_LOWER

	return !(min_lower > static_cast<double>(outward_q_safe));
}

struct OpacitySupportRowSpanState
{
	bool fail_open;
	double A;
	double B;
	double C;
	double det_lower;
	double q_safe;
	double x_extent;
	double y_extent;
};

__forceinline__ __device__ OpacitySupportRowSpanState
makeOpacitySupportRowSpanState(
	const float4 conic_opacity,
	const float outward_q_safe)
{
	OpacitySupportRowSpanState state = {};
	state.fail_open = true;
	if (!isfinite(outward_q_safe))
		return state;

	state.A = static_cast<double>(conic_opacity.x);
	state.B = static_cast<double>(conic_opacity.y);
	state.C = static_cast<double>(conic_opacity.z);
	const double product_ac = state.A * state.C;
	const double product_bb = state.B * state.B;
	const double det = product_ac - product_bb;
	if (!isfinite(state.A) || !isfinite(state.B) || !isfinite(state.C) ||
		!isfinite(det) || !(state.A > 0.0) || !(state.C > 0.0) ||
		!(det > 0.0))
		return state;

	// A lower determinant makes both projected extents and boundary roots
	// larger.  The generous double gamma allowance plus one downward ULP keeps
	// the row projection outward even for correlated float conics.
	constexpr double double_unit_roundoff =
		1.1102230246251565404236316680908203125e-16;
	constexpr double gamma64 =
		(64.0 * double_unit_roundoff) /
		(1.0 - 64.0 * double_unit_roundoff);
	const double det_margin =
		gamma64 * (fabs(product_ac) + fabs(product_bb));
	state.det_lower = nextafter(det - det_margin, -INFINITY);
	state.q_safe = static_cast<double>(outward_q_safe);
	if (!isfinite(state.det_lower) || !(state.det_lower > 0.0) ||
		!isfinite(state.q_safe) || !(state.q_safe >= 0.0))
		return state;

	const double x_extent_sq = nextafter(
		state.q_safe * state.C / state.det_lower, INFINITY);
	const double y_extent_sq = nextafter(
		state.q_safe * state.A / state.det_lower, INFINITY);
	if (!isfinite(x_extent_sq) || !isfinite(y_extent_sq) ||
		!(x_extent_sq >= 0.0) || !(y_extent_sq >= 0.0))
		return state;
	state.x_extent = nextafter(sqrt(x_extent_sq), INFINITY);
	state.y_extent = nextafter(sqrt(y_extent_sq), INFINITY);
	if (!isfinite(state.x_extent) || !isfinite(state.y_extent))
		return state;

	state.fail_open = false;
	return state;
}

__forceinline__ __device__ void includeProjectedDx(
	const double dx,
	double& dx_min,
	double& dx_max)
{
	dx_min = fmin(dx_min, dx);
	dx_max = fmax(dx_max, dx);
}

// Compute one conservative contiguous tile-x span for a tile-y band.  Convex
// ellipse projection onto x is an interval, so this replaces per-tile tests
// with at most two boundary-root solves per row.  The returned max is exclusive.
__forceinline__ __device__ int2 getOpacitySupportRowTileSpan(
	const OpacitySupportRowSpanState& state,
	const float2 point_xy,
	const int tile_y,
	const int aabb_x_min,
	const int aabb_x_max,
	const int width,
	const int height)
{
	if (aabb_x_max <= aabb_x_min)
		return {aabb_x_min, aabb_x_min};
	if (state.fail_open)
		return {aabb_x_min, aabb_x_max};

	const int pixel_y_min = tile_y * BLOCK_Y;
	const int pixel_y_max = min(height - 1, pixel_y_min + BLOCK_Y - 1);
	if (pixel_y_max < pixel_y_min)
		return {aabb_x_min, aabb_x_min};
	const double dy_min = static_cast<double>(point_xy.y) -
		static_cast<double>(static_cast<float>(pixel_y_max));
	const double dy_max = static_cast<double>(point_xy.y) -
		static_cast<double>(static_cast<float>(pixel_y_min));

	// The outward y extent proves a completely disjoint row.  Strict tests
	// retain a tangent row.
	if (dy_max < -state.y_extent || dy_min > state.y_extent)
		return {aabb_x_min, aabb_x_min};

	double dx_min = INFINITY;
	double dx_max = -INFINITY;
	constexpr double double_unit_roundoff =
		1.1102230246251565404236316680908203125e-16;
	constexpr double gamma256 =
		(256.0 * double_unit_roundoff) /
		(1.0 - 256.0 * double_unit_roundoff);

	// Unconstrained global x extrema are valid only when their y stationary
	// points lie in this band.  Broaden the membership test for division error.
	for (int sign = -1; sign <= 1; sign += 2)
	{
		const double dx = sign * state.x_extent;
		const double dy = -state.B * dx / state.C;
		const double tolerance = gamma256 *
			(fabs(dy) + fabs(dy_min) + fabs(dy_max) + 1.0);
		if (dy_min - tolerance <= dy && dy <= dy_max + tolerance)
			includeProjectedDx(dx, dx_min, dx_max);
	}

	// Otherwise an x extremum of the clipped ellipse occurs on one of the two
	// y boundaries: dx=(-B*dy +- sqrt(A*q-det*dy^2))/A.  Inflate the
	// discriminant and roots; uncertainty keeps an extra span rather than
	// shrinking it.
	for (int edge = 0; edge < 2; edge++)
	{
		const double dy = edge == 0 ? dy_min : dy_max;
		const double first = state.A * state.q_safe;
		const double second = state.det_lower * dy * dy;
		const double disc_margin = gamma256 *
			(fabs(first) + fabs(second) + 1.0);
		const double disc_upper = nextafter(
			first - second + disc_margin, INFINITY);
		if (!(disc_upper >= 0.0) || !isfinite(disc_upper))
			continue;
		const double root = nextafter(
			sqrt(disc_upper) / state.A, INFINITY);
		const double center = -state.B * dy / state.A;
		const double root_margin = gamma256 *
			(fabs(center) + fabs(root) + 1.0);
		includeProjectedDx(
			nextafter(center - root - root_margin, -INFINITY),
			dx_min,
			dx_max);
		includeProjectedDx(
			nextafter(center + root + root_margin, INFINITY),
			dx_min,
			dx_max);
	}

	if (!isfinite(dx_min) || !isfinite(dx_max) || dx_max < dx_min)
	{
		// The row intersects the outward y extent, so an empty candidate set is
		// numerical uncertainty rather than a proof of separation.
		return {aabb_x_min, aabb_x_max};
	}

	const double pixel_x_min = nextafter(
		static_cast<double>(point_xy.x) - dx_max, -INFINITY);
	const double pixel_x_max = nextafter(
		static_cast<double>(point_xy.x) - dx_min, INFINITY);
	if (!isfinite(pixel_x_min) || !isfinite(pixel_x_max))
		return {aabb_x_min, aabb_x_max};

	// Round the continuous projection outward and retain one extra integer
	// pixel on each side, matching the conservative AABB convention.
	const double integer_x_min = floor(pixel_x_min) - 1.0;
	const double integer_x_max = ceil(pixel_x_max) + 1.0;
	const double tile_x_min_double = floor(integer_x_min / BLOCK_X);
	const double tile_x_max_double = floor(integer_x_max / BLOCK_X) + 1.0;
	int tile_x_min = tile_x_min_double <= 0.0
		? 0
		: (tile_x_min_double >= static_cast<double>(aabb_x_max)
			? aabb_x_max
			: static_cast<int>(tile_x_min_double));
	int tile_x_max = tile_x_max_double <= 0.0
		? 0
		: (tile_x_max_double >= static_cast<double>(aabb_x_max)
			? aabb_x_max
			: static_cast<int>(tile_x_max_double));
	tile_x_min = max(aabb_x_min, min(aabb_x_max, tile_x_min));
	tile_x_max = max(tile_x_min, min(aabb_x_max, tile_x_max));
	return {tile_x_min, tile_x_max};
}
