/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#include "backward.h"
#include "auxiliary.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <stdexcept>
#include <type_traits>
namespace cg = cooperative_groups;

// Backward pass for conversion of spherical harmonics to RGB for
// each Gaussian.
__device__ void computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3* means, glm::vec3 campos, const float* shs, const bool* clamped, const glm::vec3* dL_dcolor, glm::vec3* dL_dmeans, glm::vec3* dL_dshs)
{
	// Compute intermediate values, as it is done during forward
	glm::vec3 pos = means[idx];
	glm::vec3 dir_orig = pos - campos;
	glm::vec3 dir = dir_orig / glm::length(dir_orig);

	glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;

	// Use PyTorch rule for clamping: if clamping was applied,
	// gradient becomes 0.
	glm::vec3 dL_dRGB = dL_dcolor[idx];
	dL_dRGB.x *= clamped[3 * idx + 0] ? 0 : 1;
	dL_dRGB.y *= clamped[3 * idx + 1] ? 0 : 1;
	dL_dRGB.z *= clamped[3 * idx + 2] ? 0 : 1;

	glm::vec3 dRGBdx(0, 0, 0);
	glm::vec3 dRGBdy(0, 0, 0);
	glm::vec3 dRGBdz(0, 0, 0);
	float x = dir.x;
	float y = dir.y;
	float z = dir.z;

	// Target location for this Gaussian to write SH gradients to
	glm::vec3* dL_dsh = dL_dshs + idx * max_coeffs;

	// No tricks here, just high school-level calculus.
	float dRGBdsh0 = SH_C0;
	dL_dsh[0] = dRGBdsh0 * dL_dRGB;
	if (deg > 0)
	{
		float dRGBdsh1 = -SH_C1 * y;
		float dRGBdsh2 = SH_C1 * z;
		float dRGBdsh3 = -SH_C1 * x;
		dL_dsh[1] = dRGBdsh1 * dL_dRGB;
		dL_dsh[2] = dRGBdsh2 * dL_dRGB;
		dL_dsh[3] = dRGBdsh3 * dL_dRGB;

		dRGBdx = -SH_C1 * sh[3];
		dRGBdy = -SH_C1 * sh[1];
		dRGBdz = SH_C1 * sh[2];

		if (deg > 1)
		{
			float xx = x * x, yy = y * y, zz = z * z;
			float xy = x * y, yz = y * z, xz = x * z;

			float dRGBdsh4 = SH_C2[0] * xy;
			float dRGBdsh5 = SH_C2[1] * yz;
			float dRGBdsh6 = SH_C2[2] * (2.f * zz - xx - yy);
			float dRGBdsh7 = SH_C2[3] * xz;
			float dRGBdsh8 = SH_C2[4] * (xx - yy);
			dL_dsh[4] = dRGBdsh4 * dL_dRGB;
			dL_dsh[5] = dRGBdsh5 * dL_dRGB;
			dL_dsh[6] = dRGBdsh6 * dL_dRGB;
			dL_dsh[7] = dRGBdsh7 * dL_dRGB;
			dL_dsh[8] = dRGBdsh8 * dL_dRGB;

			dRGBdx += SH_C2[0] * y * sh[4] + SH_C2[2] * 2.f * -x * sh[6] + SH_C2[3] * z * sh[7] + SH_C2[4] * 2.f * x * sh[8];
			dRGBdy += SH_C2[0] * x * sh[4] + SH_C2[1] * z * sh[5] + SH_C2[2] * 2.f * -y * sh[6] + SH_C2[4] * 2.f * -y * sh[8];
			dRGBdz += SH_C2[1] * y * sh[5] + SH_C2[2] * 2.f * 2.f * z * sh[6] + SH_C2[3] * x * sh[7];

			if (deg > 2)
			{
				float dRGBdsh9 = SH_C3[0] * y * (3.f * xx - yy);
				float dRGBdsh10 = SH_C3[1] * xy * z;
				float dRGBdsh11 = SH_C3[2] * y * (4.f * zz - xx - yy);
				float dRGBdsh12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
				float dRGBdsh13 = SH_C3[4] * x * (4.f * zz - xx - yy);
				float dRGBdsh14 = SH_C3[5] * z * (xx - yy);
				float dRGBdsh15 = SH_C3[6] * x * (xx - 3.f * yy);
				dL_dsh[9] = dRGBdsh9 * dL_dRGB;
				dL_dsh[10] = dRGBdsh10 * dL_dRGB;
				dL_dsh[11] = dRGBdsh11 * dL_dRGB;
				dL_dsh[12] = dRGBdsh12 * dL_dRGB;
				dL_dsh[13] = dRGBdsh13 * dL_dRGB;
				dL_dsh[14] = dRGBdsh14 * dL_dRGB;
				dL_dsh[15] = dRGBdsh15 * dL_dRGB;

				dRGBdx += (
					SH_C3[0] * sh[9] * 3.f * 2.f * xy +
					SH_C3[1] * sh[10] * yz +
					SH_C3[2] * sh[11] * -2.f * xy +
					SH_C3[3] * sh[12] * -3.f * 2.f * xz +
					SH_C3[4] * sh[13] * (-3.f * xx + 4.f * zz - yy) +
					SH_C3[5] * sh[14] * 2.f * xz +
					SH_C3[6] * sh[15] * 3.f * (xx - yy));

				dRGBdy += (
					SH_C3[0] * sh[9] * 3.f * (xx - yy) +
					SH_C3[1] * sh[10] * xz +
					SH_C3[2] * sh[11] * (-3.f * yy + 4.f * zz - xx) +
					SH_C3[3] * sh[12] * -3.f * 2.f * yz +
					SH_C3[4] * sh[13] * -2.f * xy +
					SH_C3[5] * sh[14] * -2.f * yz +
					SH_C3[6] * sh[15] * -3.f * 2.f * xy);

				dRGBdz += (
					SH_C3[1] * sh[10] * xy +
					SH_C3[2] * sh[11] * 4.f * 2.f * yz +
					SH_C3[3] * sh[12] * 3.f * (2.f * zz - xx - yy) +
					SH_C3[4] * sh[13] * 4.f * 2.f * xz +
					SH_C3[5] * sh[14] * (xx - yy));
			}
		}
	}

	// The view direction is an input to the computation. View direction
	// is influenced by the Gaussian's mean, so SHs gradients
	// must propagate back into 3D position.
	glm::vec3 dL_ddir(glm::dot(dRGBdx, dL_dRGB), glm::dot(dRGBdy, dL_dRGB), glm::dot(dRGBdz, dL_dRGB));

	// Account for normalization of direction
	float3 dL_dmean = dnormvdv(float3{ dir_orig.x, dir_orig.y, dir_orig.z }, float3{ dL_ddir.x, dL_ddir.y, dL_ddir.z });

	// Gradients of loss w.r.t. Gaussian means, but only the portion 
	// that is caused because the mean affects the view-dependent color.
	// Additional mean gradient is accumulated in below methods.
	dL_dmeans[idx] += glm::vec3(dL_dmean.x, dL_dmean.y, dL_dmean.z);
}

// Backward version of INVERSE 2D covariance matrix computation
// (due to length launched as separate kernel before other 
// backward steps contained in preprocess)
__global__ void computeCov2DCUDA(int P,
	const float3* means,
	const int* radii,
	const float* cov3Ds,
	const float h_x, float h_y,
	const float tan_fovx, float tan_fovy,
	const float* view_matrix,
	const float* dL_dconics,
	float3* dL_dmeans,
	float* dL_dcov)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	// Reading location of 3D covariance for this Gaussian
	const float* cov3D = cov3Ds + 6 * idx;

	// Fetch gradients, recompute 2D covariance and relevant 
	// intermediate forward results needed in the backward.
	float3 mean = means[idx];
	float3 dL_dconic = { dL_dconics[4 * idx], dL_dconics[4 * idx + 1], dL_dconics[4 * idx + 3] };
	float3 t = transformPoint4x3(mean, view_matrix);
	
	const float limx = 1.3f * tan_fovx;
	const float limy = 1.3f * tan_fovy;
	const float txtz = t.x / t.z;
	const float tytz = t.y / t.z;
	t.x = min(limx, max(-limx, txtz)) * t.z;
	t.y = min(limy, max(-limy, tytz)) * t.z;
	
	const float x_grad_mul = txtz < -limx || txtz > limx ? 0 : 1;
	const float y_grad_mul = tytz < -limy || tytz > limy ? 0 : 1;

	glm::mat3 J = glm::mat3(h_x / t.z, 0.0f, -(h_x * t.x) / (t.z * t.z),
		0.0f, h_y / t.z, -(h_y * t.y) / (t.z * t.z),
		0, 0, 0);

	glm::mat3 W = glm::mat3(
		view_matrix[0], view_matrix[4], view_matrix[8],
		view_matrix[1], view_matrix[5], view_matrix[9],
		view_matrix[2], view_matrix[6], view_matrix[10]);

	glm::mat3 Vrk = glm::mat3(
		cov3D[0], cov3D[1], cov3D[2],
		cov3D[1], cov3D[3], cov3D[4],
		cov3D[2], cov3D[4], cov3D[5]);

	glm::mat3 T = W * J;

	glm::mat3 cov2D = glm::transpose(T) * glm::transpose(Vrk) * T;

	// Use helper variables for 2D covariance entries. More compact.
	float a = cov2D[0][0] += 0.3f;
	float b = cov2D[0][1];
	float c = cov2D[1][1] += 0.3f;

	float denom = a * c - b * b;
	float dL_da = 0, dL_db = 0, dL_dc = 0;
	float denom2inv = 1.0f / ((denom * denom) + 0.0000001f);

	if (denom2inv != 0)
	{
		// Gradients of loss w.r.t. entries of 2D covariance matrix,
		// given gradients of loss w.r.t. conic matrix (inverse covariance matrix).
		// e.g., dL / da = dL / d_conic_a * d_conic_a / d_a
		dL_da = denom2inv * (-c * c * dL_dconic.x + 2 * b * c * dL_dconic.y + (denom - a * c) * dL_dconic.z);
		dL_dc = denom2inv * (-a * a * dL_dconic.z + 2 * a * b * dL_dconic.y + (denom - a * c) * dL_dconic.x);
		dL_db = denom2inv * 2 * (b * c * dL_dconic.x - (denom + 2 * b * b) * dL_dconic.y + a * b * dL_dconic.z);

		// Gradients of loss L w.r.t. each 3D covariance matrix (Vrk) entry, 
		// given gradients w.r.t. 2D covariance matrix (diagonal).
		// cov2D = transpose(T) * transpose(Vrk) * T;
		dL_dcov[6 * idx + 0] = (T[0][0] * T[0][0] * dL_da + T[0][0] * T[1][0] * dL_db + T[1][0] * T[1][0] * dL_dc);
		dL_dcov[6 * idx + 3] = (T[0][1] * T[0][1] * dL_da + T[0][1] * T[1][1] * dL_db + T[1][1] * T[1][1] * dL_dc);
		dL_dcov[6 * idx + 5] = (T[0][2] * T[0][2] * dL_da + T[0][2] * T[1][2] * dL_db + T[1][2] * T[1][2] * dL_dc);

		// Gradients of loss L w.r.t. each 3D covariance matrix (Vrk) entry, 
		// given gradients w.r.t. 2D covariance matrix (off-diagonal).
		// Off-diagonal elements appear twice --> double the gradient.
		// cov2D = transpose(T) * transpose(Vrk) * T;
		dL_dcov[6 * idx + 1] = 2 * T[0][0] * T[0][1] * dL_da + (T[0][0] * T[1][1] + T[0][1] * T[1][0]) * dL_db + 2 * T[1][0] * T[1][1] * dL_dc;
		dL_dcov[6 * idx + 2] = 2 * T[0][0] * T[0][2] * dL_da + (T[0][0] * T[1][2] + T[0][2] * T[1][0]) * dL_db + 2 * T[1][0] * T[1][2] * dL_dc;
		dL_dcov[6 * idx + 4] = 2 * T[0][2] * T[0][1] * dL_da + (T[0][1] * T[1][2] + T[0][2] * T[1][1]) * dL_db + 2 * T[1][1] * T[1][2] * dL_dc;
	}
	else
	{
		for (int i = 0; i < 6; i++)
			dL_dcov[6 * idx + i] = 0;
	}

	// Gradients of loss w.r.t. upper 2x3 portion of intermediate matrix T
	// cov2D = transpose(T) * transpose(Vrk) * T;
	float dL_dT00 = 2 * (T[0][0] * Vrk[0][0] + T[0][1] * Vrk[0][1] + T[0][2] * Vrk[0][2]) * dL_da +
		(T[1][0] * Vrk[0][0] + T[1][1] * Vrk[0][1] + T[1][2] * Vrk[0][2]) * dL_db;
	float dL_dT01 = 2 * (T[0][0] * Vrk[1][0] + T[0][1] * Vrk[1][1] + T[0][2] * Vrk[1][2]) * dL_da +
		(T[1][0] * Vrk[1][0] + T[1][1] * Vrk[1][1] + T[1][2] * Vrk[1][2]) * dL_db;
	float dL_dT02 = 2 * (T[0][0] * Vrk[2][0] + T[0][1] * Vrk[2][1] + T[0][2] * Vrk[2][2]) * dL_da +
		(T[1][0] * Vrk[2][0] + T[1][1] * Vrk[2][1] + T[1][2] * Vrk[2][2]) * dL_db;
	float dL_dT10 = 2 * (T[1][0] * Vrk[0][0] + T[1][1] * Vrk[0][1] + T[1][2] * Vrk[0][2]) * dL_dc +
		(T[0][0] * Vrk[0][0] + T[0][1] * Vrk[0][1] + T[0][2] * Vrk[0][2]) * dL_db;
	float dL_dT11 = 2 * (T[1][0] * Vrk[1][0] + T[1][1] * Vrk[1][1] + T[1][2] * Vrk[1][2]) * dL_dc +
		(T[0][0] * Vrk[1][0] + T[0][1] * Vrk[1][1] + T[0][2] * Vrk[1][2]) * dL_db;
	float dL_dT12 = 2 * (T[1][0] * Vrk[2][0] + T[1][1] * Vrk[2][1] + T[1][2] * Vrk[2][2]) * dL_dc +
		(T[0][0] * Vrk[2][0] + T[0][1] * Vrk[2][1] + T[0][2] * Vrk[2][2]) * dL_db;

	// Gradients of loss w.r.t. upper 3x2 non-zero entries of Jacobian matrix
	// T = W * J
	float dL_dJ00 = W[0][0] * dL_dT00 + W[0][1] * dL_dT01 + W[0][2] * dL_dT02;
	float dL_dJ02 = W[2][0] * dL_dT00 + W[2][1] * dL_dT01 + W[2][2] * dL_dT02;
	float dL_dJ11 = W[1][0] * dL_dT10 + W[1][1] * dL_dT11 + W[1][2] * dL_dT12;
	float dL_dJ12 = W[2][0] * dL_dT10 + W[2][1] * dL_dT11 + W[2][2] * dL_dT12;

	float tz = 1.f / t.z;
	float tz2 = tz * tz;
	float tz3 = tz2 * tz;

	// Gradients of loss w.r.t. transformed Gaussian mean t
	float dL_dtx = x_grad_mul * -h_x * tz2 * dL_dJ02;
	float dL_dty = y_grad_mul * -h_y * tz2 * dL_dJ12;
	float dL_dtz = -h_x * tz2 * dL_dJ00 - h_y * tz2 * dL_dJ11 + (2 * h_x * t.x) * tz3 * dL_dJ02 + (2 * h_y * t.y) * tz3 * dL_dJ12;

	// Account for transformation of mean to t
	// t = transformPoint4x3(mean, view_matrix);
	float3 dL_dmean = transformVec4x3Transpose({ dL_dtx, dL_dty, dL_dtz }, view_matrix);

	// Gradients of loss w.r.t. Gaussian means, but only the portion 
	// that is caused because the mean affects the covariance matrix.
	// Additional mean gradient is accumulated in BACKWARD::preprocess.
	dL_dmeans[idx] = dL_dmean;
}

// Backward pass for the conversion of scale and rotation to a 
// 3D covariance matrix for each Gaussian. 
__device__ void computeCov3D(int idx, const glm::vec3 scale, float mod, const glm::vec4 rot, const float* dL_dcov3Ds, glm::vec3* dL_dscales, glm::vec4* dL_drots)
{
	// Recompute (intermediate) results for the 3D covariance computation.
	glm::vec4 q = rot;// / glm::length(rot);
	float r = q.x;
	float x = q.y;
	float y = q.z;
	float z = q.w;

	glm::mat3 R = glm::mat3(
		1.f - 2.f * (y * y + z * z), 2.f * (x * y - r * z), 2.f * (x * z + r * y),
		2.f * (x * y + r * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z - r * x),
		2.f * (x * z - r * y), 2.f * (y * z + r * x), 1.f - 2.f * (x * x + y * y)
	);

	glm::mat3 S = glm::mat3(1.0f);

	glm::vec3 s = mod * scale;
	S[0][0] = s.x;
	S[1][1] = s.y;
	S[2][2] = s.z;

	glm::mat3 M = S * R;

	const float* dL_dcov3D = dL_dcov3Ds + 6 * idx;

	glm::vec3 dunc(dL_dcov3D[0], dL_dcov3D[3], dL_dcov3D[5]);
	glm::vec3 ounc = 0.5f * glm::vec3(dL_dcov3D[1], dL_dcov3D[2], dL_dcov3D[4]);

	// Convert per-element covariance loss gradients to matrix form
	glm::mat3 dL_dSigma = glm::mat3(
		dL_dcov3D[0], 0.5f * dL_dcov3D[1], 0.5f * dL_dcov3D[2],
		0.5f * dL_dcov3D[1], dL_dcov3D[3], 0.5f * dL_dcov3D[4],
		0.5f * dL_dcov3D[2], 0.5f * dL_dcov3D[4], dL_dcov3D[5]
	);

	// Compute loss gradient w.r.t. matrix M
	// dSigma_dM = 2 * M
	glm::mat3 dL_dM = 2.0f * M * dL_dSigma;

	glm::mat3 Rt = glm::transpose(R);
	glm::mat3 dL_dMt = glm::transpose(dL_dM);

	// Gradients of loss w.r.t. scale
	glm::vec3* dL_dscale = dL_dscales + idx;
	dL_dscale->x = glm::dot(Rt[0], dL_dMt[0]);
	dL_dscale->y = glm::dot(Rt[1], dL_dMt[1]);
	dL_dscale->z = glm::dot(Rt[2], dL_dMt[2]);

	dL_dMt[0] *= s.x;
	dL_dMt[1] *= s.y;
	dL_dMt[2] *= s.z;

	// Gradients of loss w.r.t. normalized quaternion
	glm::vec4 dL_dq;
	dL_dq.x = 2 * z * (dL_dMt[0][1] - dL_dMt[1][0]) + 2 * y * (dL_dMt[2][0] - dL_dMt[0][2]) + 2 * x * (dL_dMt[1][2] - dL_dMt[2][1]);
	dL_dq.y = 2 * y * (dL_dMt[1][0] + dL_dMt[0][1]) + 2 * z * (dL_dMt[2][0] + dL_dMt[0][2]) + 2 * r * (dL_dMt[1][2] - dL_dMt[2][1]) - 4 * x * (dL_dMt[2][2] + dL_dMt[1][1]);
	dL_dq.z = 2 * x * (dL_dMt[1][0] + dL_dMt[0][1]) + 2 * r * (dL_dMt[2][0] - dL_dMt[0][2]) + 2 * z * (dL_dMt[1][2] + dL_dMt[2][1]) - 4 * y * (dL_dMt[2][2] + dL_dMt[0][0]);
	dL_dq.w = 2 * r * (dL_dMt[0][1] - dL_dMt[1][0]) + 2 * x * (dL_dMt[2][0] + dL_dMt[0][2]) + 2 * y * (dL_dMt[1][2] + dL_dMt[2][1]) - 4 * z * (dL_dMt[1][1] + dL_dMt[0][0]);

	// Gradients of loss w.r.t. unnormalized quaternion
	float4* dL_drot = (float4*)(dL_drots + idx);
	*dL_drot = float4{ dL_dq.x, dL_dq.y, dL_dq.z, dL_dq.w };//dnormvdv(float4{ rot.x, rot.y, rot.z, rot.w }, float4{ dL_dq.x, dL_dq.y, dL_dq.z, dL_dq.w });
}

// Backward pass of the preprocessing steps, except
// for the covariance computation and inversion
// (those are handled by a previous kernel call)
template<int C>
__global__ void preprocessCUDA(
	int P, int D, int M,
	const float3* means,
	const int* radii,
	const float* shs,
	const bool* clamped,
	const glm::vec3* scales,
	const glm::vec4* rotations,
	const float scale_modifier,
	const float* proj,
	const glm::vec3* campos,
	const float3* dL_dmean2D,
	glm::vec3* dL_dmeans,
	float* dL_dcolor,//TODO: this should be change to const float*, because we do not modify dL_dcolor in preprocessCUDA backward. 
	float* dL_dcov3D,
	float* dL_dsh,
	glm::vec3* dL_dscale,
	glm::vec4* dL_drot)
{
	auto idx = cg::this_grid().thread_rank();
	if (idx >= P || !(radii[idx] > 0))
		return;

	float3 m = means[idx];

	// Taking care of gradients from the screenspace points
	float4 m_hom = transformPoint4x4(m, proj);
	float m_w = 1.0f / (m_hom.w + 0.0000001f);

	// Compute loss gradient w.r.t. 3D means due to gradients of 2D means
	// from rendering procedure
	glm::vec3 dL_dmean;
	float mul1 = (proj[0] * m.x + proj[4] * m.y + proj[8] * m.z + proj[12]) * m_w * m_w;
	float mul2 = (proj[1] * m.x + proj[5] * m.y + proj[9] * m.z + proj[13]) * m_w * m_w;
	dL_dmean.x = (proj[0] * m_w - proj[3] * mul1) * dL_dmean2D[idx].x + (proj[1] * m_w - proj[3] * mul2) * dL_dmean2D[idx].y;
	dL_dmean.y = (proj[4] * m_w - proj[7] * mul1) * dL_dmean2D[idx].x + (proj[5] * m_w - proj[7] * mul2) * dL_dmean2D[idx].y;
	dL_dmean.z = (proj[8] * m_w - proj[11] * mul1) * dL_dmean2D[idx].x + (proj[9] * m_w - proj[11] * mul2) * dL_dmean2D[idx].y;

	// That's the second part of the mean gradient. Previous computation
	// of cov2D and following SH conversion also affects it.
	dL_dmeans[idx] += dL_dmean;

	// Compute gradient updates due to computing colors from SHs
	if (shs)
		computeColorFromSH(idx, D, M, (glm::vec3*)means, *campos, shs, clamped, (glm::vec3*)dL_dcolor, (glm::vec3*)dL_dmeans, (glm::vec3*)dL_dsh);

	// Compute gradient updates due to computing covariance from scale/rotation
	if (scales)
		computeCov3D(idx, scales[idx], scale_modifier, rotations[idx], dL_dcov3D, dL_dscale, dL_drot);
}

template <bool ACTIVE_INTERSECTION_COMPACTION>
using CollectedIndex = typename std::conditional<
	ACTIVE_INTERSECTION_COMPACTION,
	uint2,
	int>::type;

template <bool ACTIVE_INTERSECTION_COMPACTION>
__forceinline__ __device__ void setCollectedIndex(
	CollectedIndex<ACTIVE_INTERSECTION_COMPACTION>& entry,
	const int gaussian_id,
	const uint32_t original_intersection)
{
	if constexpr (ACTIVE_INTERSECTION_COMPACTION)
		entry = make_uint2(
			static_cast<uint32_t>(gaussian_id), original_intersection);
	else
		entry = gaussian_id;
}

template <bool ACTIVE_INTERSECTION_COMPACTION>
__forceinline__ __device__ int getCollectedGaussianId(
	const CollectedIndex<ACTIVE_INTERSECTION_COMPACTION>& entry)
{
	if constexpr (ACTIVE_INTERSECTION_COMPACTION)
		return static_cast<int>(entry.x);
	else
		return entry;
}

template <bool ACTIVE_INTERSECTION_COMPACTION>
__forceinline__ __device__ uint32_t getCollectedOriginalIntersection(
	const CollectedIndex<ACTIVE_INTERSECTION_COMPACTION>& entry)
{
	if constexpr (ACTIVE_INTERSECTION_COMPACTION)
		return entry.y;
	else
		return 0;
}

template <uint32_t C, bool ACTIVE_INTERSECTION_COMPACTION, bool BLOCK_REDUCE>
struct RenderShared;

// Plain and warp-reduced kernels contain exactly the four legacy tile caches.
// The collected-index element expands from int to uint2 only for compaction.
template <uint32_t C, bool ACTIVE_INTERSECTION_COMPACTION>
struct RenderShared<C, ACTIVE_INTERSECTION_COMPACTION, false>
{
	CollectedIndex<ACTIVE_INTERSECTION_COMPACTION>
		collected_index[BLOCK_SIZE];
	float2 collected_xy[BLOCK_SIZE];
	float4 collected_conic_opacity[BLOCK_SIZE];
	float collected_colors[C * BLOCK_SIZE];
};

// Block reduction alone instantiates its partial-sum caches.  Keeping these
// members out of the false specialization prevents nvcc from reserving a
// residual shared-memory region in legacy/plain kernels.
template <uint32_t C, bool ACTIVE_INTERSECTION_COMPACTION>
struct RenderShared<C, ACTIVE_INTERSECTION_COMPACTION, true>
	: RenderShared<C, ACTIVE_INTERSECTION_COMPACTION, false>
{
	static constexpr uint32_t WARPS_PER_BLOCK = BLOCK_SIZE / 32;
	static constexpr uint32_t BATCH_SIZE = WARPS_PER_BLOCK;
	float block_warp_dcolors[
		C * BATCH_SIZE * WARPS_PER_BLOCK];
	float block_warp_dmean_x[BATCH_SIZE * WARPS_PER_BLOCK];
	float block_warp_dmean_y[BATCH_SIZE * WARPS_PER_BLOCK];
	float block_warp_dconic_x[BATCH_SIZE * WARPS_PER_BLOCK];
	float block_warp_dconic_y[BATCH_SIZE * WARPS_PER_BLOCK];
	float block_warp_dconic_w[BATCH_SIZE * WARPS_PER_BLOCK];
	float block_warp_dopacity[BATCH_SIZE * WARPS_PER_BLOCK];
	uint32_t block_warp_contributed[BATCH_SIZE * WARPS_PER_BLOCK];
};

// Lock the default path to the four historical tile caches.  CUDA 12.8's
// sm_90 cubin reports an additional toolchain-reserved 1 KiB, but that is not
// part of this object (the regression test measures both quantities).
static_assert(
	sizeof(RenderShared<3, false, false>) == 10240,
	"inactive render shared state must retain the 10 KiB legacy layout");
static_assert(
	sizeof(RenderShared<3, true, false>) == 11264,
	"active compaction adds exactly one uint32 per tile intersection");

// Backward version of the rendering procedure.
template <
	uint32_t C,
	bool USE_CONTRIBUTION_BITSET,
	bool WARP_REDUCE,
	bool BLOCK_REDUCE,
	bool ACTIVE_INTERSECTION_COMPACTION,
	bool BACKWARD_ACTIVE_INTERSECTION_SKIP>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
	const uint2* __restrict__ ranges,
	const uint32_t* __restrict__ point_list,
	const uint32_t* __restrict__ compact_range_words,
	const uint32_t* __restrict__ compact_point_list,
	const uint32_t* __restrict__ original_intersection_ids,
	int W, int H,
	const float* __restrict__ bg_color,
	const float2* __restrict__ points_xy_image,
	const float4* __restrict__ conic_opacity,
	const float* __restrict__ colors,
	const float* __restrict__ final_Ts,
	const uint32_t* __restrict__ n_contrib,
	const uint32_t* __restrict__ contribution_bitset,
	const bool* __restrict__ compute_locally,
	const float* __restrict__ dL_dpixels,
	float3* __restrict__ dL_dmean2D,
	float4* __restrict__ dL_dconic2D,
	float* __restrict__ dL_dopacity,
	float* __restrict__ dL_dcolors)
{
	// We rasterize again. Compute necessary block info.
	auto block = cg::this_thread_block();

	// method 1
	// const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	// auto block_id = block.group_index().y * horizontal_blocks + block.group_index().x;

	// method 2: this seems to be faster than others, in set of experiments: fix_com_loc_flc_1/2/3
	const uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	auto block_id = block.group_index().y * horizontal_blocks + block.group_index().x;
	if (!compute_locally[block_id])
		return;

	// method 3
	// __shared__ bool compute_locally_this_tile;
	// __shared__ uint2 range_this_tile;
	// if (block.thread_rank() == 0)
	// {
	// 	uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
	// 	// TODO: in some cornor cases, todo==0 does not mean it is not computed locally.
	// 	auto block_id = block.group_index().y * horizontal_blocks + block.group_index().x;
	// 	compute_locally_this_tile = compute_locally[block_id];
	// 	range_this_tile = ranges[block_id];
	// }
	// block.sync();
	// if (!compute_locally_this_tile)
	// 	return;

	const uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
	const uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
	const uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
	const uint32_t pix_id = W * pix.y + pix.x;
	const float2 pixf = { (float)pix.x, (float)pix.y };

	const bool inside = pix.x < W&& pix.y < H;
	// method 1 and 2
	const uint2 original_range = ranges[block_id];
	const uint2 range = ACTIVE_INTERSECTION_COMPACTION
		? make_uint2(
			compact_range_words[2 * block_id],
			compact_range_words[2 * block_id + 1])
		: original_range;
	// method 3
	// const uint2 range = range_this_tile;

	const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);

	bool done = !inside;
	int toDo = range.y - range.x;

	// RuntimeError: CUDA error: an illegal memory access was encountered
	// CUDA kernel errors might be asynchronously reported at some other API call, so the stacktrace below might be incorrect.
	// For debugging consider passing CUDA_LAUNCH_BLOCKING=1.

	__shared__ RenderShared<
		C,
		ACTIVE_INTERSECTION_COMPACTION,
		BLOCK_REDUCE> shared;
	constexpr uint32_t WARP_SIZE = 32;
	constexpr uint32_t WARPS_PER_BLOCK = BLOCK_SIZE / WARP_SIZE;
	constexpr uint32_t WORDS_PER_INTERSECTION = BLOCK_SIZE / WARP_SIZE;
	constexpr uint32_t BLOCK_REDUCTION_BATCH_SIZE = WARPS_PER_BLOCK;
	static_assert(
		BLOCK_SIZE % WARP_SIZE == 0,
		"block-reduced backward requires complete warps");
	static_assert(
		!BACKWARD_ACTIVE_INTERSECTION_SKIP || USE_CONTRIBUTION_BITSET,
		"backward active-intersection skip requires the contribution bitset");
	static_assert(
		!BACKWARD_ACTIVE_INTERSECTION_SKIP ||
			!ACTIVE_INTERSECTION_COMPACTION,
		"backward active-intersection skip and global compaction are exclusive");
	static_assert(
		!BACKWARD_ACTIVE_INTERSECTION_SKIP || !BLOCK_REDUCE,
		"backward active-intersection skip does not support block reduction");

	// In the forward, we stored the final value for T, the
	// product of all (1 - alpha) factors. 
	const float T_final = inside ? final_Ts[pix_id] : 0;
	float T = T_final;

	// We start from the back. The ID of the last contributing
	// Gaussian is known from each pixel from the forward.
	uint32_t contributor = toDo;
	const int last_contributor = inside ? n_contrib[pix_id] : 0;

	float accum_rec[C] = { 0 };
	float dL_dpixel[C];
	if (inside)
		for (int i = 0; i < C; i++)
			dL_dpixel[i] = dL_dpixels[i * H * W + pix_id];

	float last_alpha = 0;
	float last_color[C] = { 0 };

	// Gradient of pixel coordinate w.r.t. normalized 
	// screen-space viewport corrdinates (-1 to 1)
	const float ddelx_dx = 0.5 * W;
	const float ddely_dy = 0.5 * H;

	// Traverse all Gaussians
	for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
	{
		// Load auxiliary data into shared memory, start in the BACK
		// and load them in revers order.
		block.sync();
		const int progress = i * BLOCK_SIZE + block.thread_rank();
		if (range.x + progress < range.y)
		{
			const uint32_t reverse_index = range.y - progress - 1;
			bool load_intersection = true;
			if constexpr (BACKWARD_ACTIVE_INTERSECTION_SKIP)
			{
				uint32_t active_union = 0;
#pragma unroll
				for (uint32_t word = 0; word < WORDS_PER_INTERSECTION; word++)
					active_union |= contribution_bitset[
						reverse_index * WORDS_PER_INTERSECTION + word];
				load_intersection = active_union != 0;
				if (!load_intersection)
					setCollectedIndex<ACTIVE_INTERSECTION_COMPACTION>(
						shared.collected_index[block.thread_rank()],
						-1,
						0);
			}

			if (load_intersection)
			{
				const int coll_id = ACTIVE_INTERSECTION_COMPACTION
					? compact_point_list[reverse_index]
					: point_list[reverse_index];
				setCollectedIndex<ACTIVE_INTERSECTION_COMPACTION>(
					shared.collected_index[block.thread_rank()],
					coll_id,
					ACTIVE_INTERSECTION_COMPACTION
						? original_intersection_ids[reverse_index]
						: 0);
				shared.collected_xy[block.thread_rank()] =
					points_xy_image[coll_id];
				shared.collected_conic_opacity[block.thread_rank()] =
					conic_opacity[coll_id];
				for (int i = 0; i < C; i++)
					shared.collected_colors[
						i * BLOCK_SIZE + block.thread_rank()] =
						colors[coll_id * C + i];
			}
		}
		block.sync();

		// Iterate over Gaussians
		for (int j = 0; j < min(BLOCK_SIZE, toDo); j++)
		{
			// This sentinel is shared and indexed only by j, so every thread in
			// the tile takes the same branch.  It must precede the warp path and
			// every possible block-wide barrier.
			if constexpr (BACKWARD_ACTIVE_INTERSECTION_SKIP)
			{
				if (getCollectedGaussianId<ACTIVE_INTERSECTION_COMPACTION>(
						shared.collected_index[j]) < 0)
					continue;
			}

			if constexpr (WARP_REDUCE || BLOCK_REDUCE)
			{
				// Keep every lane on the same Gaussian.  In particular, edge
				// pixels must not continue before a fixed-warp collective: CUDA
				// independent thread scheduling does not guarantee that a dynamic
				// coalesced group reconverges at the same loop iteration.  Invalid
				// lanes contribute exact zeros through pixel_contributed instead.

				// Every active lane in a warp is visiting the same sorted
				// tile--Gaussian entry.  Preserve all per-pixel equations and
				// recurrence updates, then reduce only the nine independent
				// global gradient increments before issuing atomics.  In block
				// mode, inactive edge lanes contribute zeros but still take part
				// in every synchronization and reduction.
				const uint32_t intersection =
					ACTIVE_INTERSECTION_COMPACTION
					? getCollectedOriginalIntersection<
						ACTIVE_INTERSECTION_COMPACTION>(
							shared.collected_index[j])
					: range.y - (i * BLOCK_SIZE + j) - 1;
				if (!done && !ACTIVE_INTERSECTION_COMPACTION &&
					!BACKWARD_ACTIVE_INTERSECTION_SKIP)
					contributor--;
				bool pixel_contributed = !done &&
					(ACTIVE_INTERSECTION_COMPACTION ||
						BACKWARD_ACTIVE_INTERSECTION_SKIP
					? intersection - original_range.x < last_contributor
					: contributor < last_contributor);
				if (USE_CONTRIBUTION_BITSET && pixel_contributed)
				{
					const uint32_t thread_rank = block.thread_rank();
					const uint32_t word = thread_rank / 32;
					const uint32_t bit = 1u << (thread_rank & 31);
					pixel_contributed = (contribution_bitset[
						intersection * (BLOCK_SIZE / 32) + word] & bit) != 0;
				}

				float local_dcolor[C] = { 0 };
				float local_dmean_x = 0.0f;
				float local_dmean_y = 0.0f;
				float local_dconic_x = 0.0f;
				float local_dconic_y = 0.0f;
				float local_dconic_w = 0.0f;
				float local_dopacity = 0.0f;
				const int global_id = getCollectedGaussianId<
					ACTIVE_INTERSECTION_COMPACTION>(
						shared.collected_index[j]);

				if (pixel_contributed)
				{
					const float2 xy = shared.collected_xy[j];
					const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
					const float4 con_o =
						shared.collected_conic_opacity[j];
					const float power = -0.5f *
						(con_o.x * d.x * d.x + con_o.z * d.y * d.y) -
						con_o.y * d.x * d.y;
					if (power > 0.0f)
						pixel_contributed = false;

					float G = 0.0f;
					float alpha = 0.0f;
					if (pixel_contributed)
					{
						G = exp(power);
						alpha = min(0.99f, con_o.w * G);
						if (alpha < 1.0f / 255.0f)
							pixel_contributed = false;
					}

					if (pixel_contributed)
					{
						T = T / (1.f - alpha);
						const float dchannel_dcolor = alpha * T;
						float dL_dalpha = 0.0f;
						for (int ch = 0; ch < C; ch++)
						{
							const float c =
								shared.collected_colors[ch * BLOCK_SIZE + j];
							accum_rec[ch] = last_alpha * last_color[ch] +
								(1.f - last_alpha) * accum_rec[ch];
							last_color[ch] = c;
							const float dL_dchannel = dL_dpixel[ch];
							dL_dalpha +=
								(c - accum_rec[ch]) * dL_dchannel;
							local_dcolor[ch] =
								dchannel_dcolor * dL_dchannel;
						}
						dL_dalpha *= T;
						last_alpha = alpha;

						float bg_dot_dpixel = 0.0f;
						for (int ch = 0; ch < C; ch++)
							bg_dot_dpixel += bg_color[ch] * dL_dpixel[ch];
						dL_dalpha += (-T_final / (1.f - alpha)) *
							bg_dot_dpixel;

						const float dL_dG = con_o.w * dL_dalpha;
						const float gdx = G * d.x;
						const float gdy = G * d.y;
						const float dG_ddelx =
							-gdx * con_o.x - gdy * con_o.y;
						const float dG_ddely =
							-gdy * con_o.z - gdx * con_o.y;

						local_dmean_x = dL_dG * dG_ddelx * ddelx_dx;
						local_dmean_y = dL_dG * dG_ddely * ddely_dy;
						local_dconic_x = -0.5f * gdx * d.x * dL_dG;
						local_dconic_y = -0.5f * gdx * d.y * dL_dG;
						local_dconic_w = -0.5f * gdy * d.y * dL_dG;
						local_dopacity = G * dL_dalpha;
					}
				}

				if constexpr (BLOCK_REDUCE)
				{
					// Each warp writes one partial for a batch of Gaussians.
					// A single block barrier then makes every partial visible, and
					// the eight warps finalize disjoint entries.  This amortizes
					// the required barrier pair without changing the per-pixel
					// recurrence or the one-atomic-set-per-block/Gaussian contract.
					auto warp = cg::tiled_partition<WARP_SIZE>(block);
					const uint32_t lane = warp.thread_rank();
					const uint32_t warp_id =
						block.thread_rank() / WARP_SIZE;
					const uint32_t batch_slot =
						j % BLOCK_REDUCTION_BATCH_SIZE;
					const uint32_t partial_base =
						batch_slot * WARPS_PER_BLOCK;
					const uint32_t contributing_mask = __ballot_sync(
						0xffffffffu, pixel_contributed);

					for (int ch = 0; ch < C; ch++)
					{
						const float sum = cg::reduce(
							warp, local_dcolor[ch], cg::plus<float>());
						if (lane == 0)
							shared.block_warp_dcolors[
								(batch_slot * C + ch) * WARPS_PER_BLOCK +
								warp_id] = sum;
					}
					const float sum_mean_x = cg::reduce(
						warp, local_dmean_x, cg::plus<float>());
					const float sum_mean_y = cg::reduce(
						warp, local_dmean_y, cg::plus<float>());
					const float sum_conic_x = cg::reduce(
						warp, local_dconic_x, cg::plus<float>());
					const float sum_conic_y = cg::reduce(
						warp, local_dconic_y, cg::plus<float>());
					const float sum_conic_w = cg::reduce(
						warp, local_dconic_w, cg::plus<float>());
					const float sum_opacity = cg::reduce(
						warp, local_dopacity, cg::plus<float>());
					if (lane == 0)
					{
						shared.block_warp_dmean_x[partial_base + warp_id] =
							sum_mean_x;
						shared.block_warp_dmean_y[partial_base + warp_id] =
							sum_mean_y;
						shared.block_warp_dconic_x[partial_base + warp_id] =
							sum_conic_x;
						shared.block_warp_dconic_y[partial_base + warp_id] =
							sum_conic_y;
						shared.block_warp_dconic_w[partial_base + warp_id] =
							sum_conic_w;
						shared.block_warp_dopacity[partial_base + warp_id] =
							sum_opacity;
						shared.block_warp_contributed[
							partial_base + warp_id] =
							contributing_mask != 0;
					}

					const int gaussian_count = min(BLOCK_SIZE, toDo);
					const bool flush_batch =
						batch_slot + 1 == BLOCK_REDUCTION_BATCH_SIZE ||
						j + 1 == gaussian_count;
					if (flush_batch)
					{
						block.sync();
						const uint32_t batch_count = batch_slot + 1;
						for (uint32_t output_slot = warp_id;
							output_slot < batch_count;
							output_slot += WARPS_PER_BLOCK)
						{
							const uint32_t output_base =
								output_slot * WARPS_PER_BLOCK;
							const int batch_start =
								j - static_cast<int>(batch_slot);
							const int target_global_id =
								getCollectedGaussianId<
									ACTIVE_INTERSECTION_COMPACTION>(
										shared.collected_index[
											batch_start +
											static_cast<int>(output_slot)]);
							bool block_contributed = false;
							if (lane == 0)
							{
								for (uint32_t source_warp = 0;
									source_warp < WARPS_PER_BLOCK;
									source_warp++)
								{
									block_contributed |=
										shared.block_warp_contributed[
											output_base + source_warp] != 0;
								}
							}

							for (int ch = 0; ch < C; ch++)
							{
								float sum = lane < WARPS_PER_BLOCK
									? shared.block_warp_dcolors[
										(output_slot * C + ch) *
											WARPS_PER_BLOCK + lane]
									: 0.0f;
								sum = cg::reduce(warp, sum, cg::plus<float>());
								if (lane == 0 && block_contributed)
									atomicAdd(
										&dL_dcolors[target_global_id * C + ch],
										sum);
							}

							float block_sum_mean_x = lane < WARPS_PER_BLOCK
								? shared.block_warp_dmean_x[output_base + lane] : 0.0f;
							float block_sum_mean_y = lane < WARPS_PER_BLOCK
								? shared.block_warp_dmean_y[output_base + lane] : 0.0f;
							float block_sum_conic_x = lane < WARPS_PER_BLOCK
								? shared.block_warp_dconic_x[output_base + lane] : 0.0f;
							float block_sum_conic_y = lane < WARPS_PER_BLOCK
								? shared.block_warp_dconic_y[output_base + lane] : 0.0f;
							float block_sum_conic_w = lane < WARPS_PER_BLOCK
								? shared.block_warp_dconic_w[output_base + lane] : 0.0f;
							float block_sum_opacity = lane < WARPS_PER_BLOCK
								? shared.block_warp_dopacity[output_base + lane] : 0.0f;
							block_sum_mean_x = cg::reduce(
								warp, block_sum_mean_x, cg::plus<float>());
							block_sum_mean_y = cg::reduce(
								warp, block_sum_mean_y, cg::plus<float>());
							block_sum_conic_x = cg::reduce(
								warp, block_sum_conic_x, cg::plus<float>());
							block_sum_conic_y = cg::reduce(
								warp, block_sum_conic_y, cg::plus<float>());
							block_sum_conic_w = cg::reduce(
								warp, block_sum_conic_w, cg::plus<float>());
							block_sum_opacity = cg::reduce(
								warp, block_sum_opacity, cg::plus<float>());
							if (lane == 0 && block_contributed)
							{
								atomicAdd(
									&dL_dmean2D[target_global_id].x,
									block_sum_mean_x);
								atomicAdd(
									&dL_dmean2D[target_global_id].y,
									block_sum_mean_y);
								atomicAdd(
									&dL_dconic2D[target_global_id].x,
									block_sum_conic_x);
								atomicAdd(
									&dL_dconic2D[target_global_id].y,
									block_sum_conic_y);
								atomicAdd(
									&dL_dconic2D[target_global_id].w,
									block_sum_conic_w);
								atomicAdd(
									&dL_dopacity[target_global_id],
									block_sum_opacity);
							}
						}
						// No warp may reuse this shared batch until
						// every output warp has consumed its partial sums.
						block.sync();
					}
				}
				else
				{
					auto warp = cg::tiled_partition<WARP_SIZE>(block);
					if (!warp.any(pixel_contributed))
						continue;
					for (int ch = 0; ch < C; ch++)
					{
						const float sum = cg::reduce(
							warp, local_dcolor[ch], cg::plus<float>());
						if (warp.thread_rank() == 0)
							atomicAdd(&dL_dcolors[global_id * C + ch], sum);
					}
					const float sum_mean_x = cg::reduce(
						warp, local_dmean_x, cg::plus<float>());
					const float sum_mean_y = cg::reduce(
						warp, local_dmean_y, cg::plus<float>());
					const float sum_conic_x = cg::reduce(
						warp, local_dconic_x, cg::plus<float>());
					const float sum_conic_y = cg::reduce(
						warp, local_dconic_y, cg::plus<float>());
					const float sum_conic_w = cg::reduce(
						warp, local_dconic_w, cg::plus<float>());
					const float sum_opacity = cg::reduce(
						warp, local_dopacity, cg::plus<float>());
					if (warp.thread_rank() == 0)
					{
						atomicAdd(&dL_dmean2D[global_id].x, sum_mean_x);
						atomicAdd(&dL_dmean2D[global_id].y, sum_mean_y);
						atomicAdd(&dL_dconic2D[global_id].x, sum_conic_x);
						atomicAdd(&dL_dconic2D[global_id].y, sum_conic_y);
						atomicAdd(&dL_dconic2D[global_id].w, sum_conic_w);
						atomicAdd(&dL_dopacity[global_id], sum_opacity);
					}
				}
				continue;
			}

			if (done)
				continue;

			// Keep track of current Gaussian ID. Skip, if this one
			// is behind the last contributor for this pixel.
			const uint32_t intersection = ACTIVE_INTERSECTION_COMPACTION
				? getCollectedOriginalIntersection<
					ACTIVE_INTERSECTION_COMPACTION>(
						shared.collected_index[j])
				: range.y - (i * BLOCK_SIZE + j) - 1;
			if (ACTIVE_INTERSECTION_COMPACTION ||
				BACKWARD_ACTIVE_INTERSECTION_SKIP)
			{
				if (intersection - original_range.x >= last_contributor)
					continue;
			}
			else
			{
				contributor--;
				if (contributor >= last_contributor)
					continue;
			}

			// Test the exact forward contribution bit before reloading the
			// Gaussian's floating-point state or evaluating power/exp.  The
			// reverse point-list position below is the same sorted
			// tile--Gaussian intersection used by the forward kernel.
			if (USE_CONTRIBUTION_BITSET)
			{
				const uint32_t thread_rank = block.thread_rank();
				const uint32_t word = thread_rank / 32;
				const uint32_t bit = 1u << (thread_rank & 31);
				if ((contribution_bitset[
						intersection * (BLOCK_SIZE / 32) + word] & bit) == 0)
					continue;
			}

			// Compute blending values, as before.
			const float2 xy = shared.collected_xy[j];
			const float2 d = { xy.x - pixf.x, xy.y - pixf.y };
			const float4 con_o = shared.collected_conic_opacity[j];
			const float power = -0.5f * (con_o.x * d.x * d.x + con_o.z * d.y * d.y) - con_o.y * d.x * d.y;
			if (power > 0.0f)
				continue;

			const float G = exp(power);
			const float alpha = min(0.99f, con_o.w * G);
			if (alpha < 1.0f / 255.0f)
				continue;

			T = T / (1.f - alpha);
			const float dchannel_dcolor = alpha * T;

			// Propagate gradients to per-Gaussian colors and keep
			// gradients w.r.t. alpha (blending factor for a Gaussian/pixel
			// pair).
			float dL_dalpha = 0.0f;
			const int global_id = getCollectedGaussianId<
				ACTIVE_INTERSECTION_COMPACTION>(shared.collected_index[j]);
			for (int ch = 0; ch < C; ch++)
			{
				const float c = shared.collected_colors[ch * BLOCK_SIZE + j];
				// Update last color (to be used in the next iteration)
				accum_rec[ch] = last_alpha * last_color[ch] + (1.f - last_alpha) * accum_rec[ch];
				last_color[ch] = c;

				const float dL_dchannel = dL_dpixel[ch];
				dL_dalpha += (c - accum_rec[ch]) * dL_dchannel;
				// Update the gradients w.r.t. color of the Gaussian. 
				// Atomic, since this pixel is just one of potentially
				// many that were affected by this Gaussian.
				atomicAdd(&(dL_dcolors[global_id * C + ch]), dchannel_dcolor * dL_dchannel);
			}
			dL_dalpha *= T;
			// Update last alpha (to be used in the next iteration)
			last_alpha = alpha;

			// Account for fact that alpha also influences how much of
			// the background color is added if nothing left to blend
			float bg_dot_dpixel = 0;
			for (int i = 0; i < C; i++)
				bg_dot_dpixel += bg_color[i] * dL_dpixel[i];
			dL_dalpha += (-T_final / (1.f - alpha)) * bg_dot_dpixel;


			// Helpful reusable temporary variables
			const float dL_dG = con_o.w * dL_dalpha;
			const float gdx = G * d.x;
			const float gdy = G * d.y;
			const float dG_ddelx = -gdx * con_o.x - gdy * con_o.y;
			const float dG_ddely = -gdy * con_o.z - gdx * con_o.y;

			// Update gradients w.r.t. 2D mean position of the Gaussian
			atomicAdd(&dL_dmean2D[global_id].x, dL_dG * dG_ddelx * ddelx_dx);
			atomicAdd(&dL_dmean2D[global_id].y, dL_dG * dG_ddely * ddely_dy);

			// Update gradients w.r.t. 2D covariance (2x2 matrix, symmetric)
			atomicAdd(&dL_dconic2D[global_id].x, -0.5f * gdx * d.x * dL_dG);
			atomicAdd(&dL_dconic2D[global_id].y, -0.5f * gdx * d.y * dL_dG);
			atomicAdd(&dL_dconic2D[global_id].w, -0.5f * gdy * d.y * dL_dG);

			// Update gradients w.r.t. opacity of the Gaussian
			atomicAdd(&(dL_dopacity[global_id]), G * dL_dalpha);
		}
	}
}

void BACKWARD::preprocess(
	int P, int D, int M,
	const float3* means3D,
	const int* radii,
	const float* shs,
	const bool* clamped,
	const glm::vec3* scales,
	const glm::vec4* rotations,
	const float scale_modifier,
	const float* cov3Ds,
	const float* viewmatrix,
	const float* projmatrix,
	const float focal_x, float focal_y,
	const float tan_fovx, float tan_fovy,
	const glm::vec3* campos,
	const float3* dL_dmean2D,
	const float* dL_dconic,
	glm::vec3* dL_dmean3D,
	float* dL_dcolor,
	float* dL_dcov3D,
	float* dL_dsh,
	glm::vec3* dL_dscale,
	glm::vec4* dL_drot)
{
	// Propagate gradients for the path of 2D conic matrix computation. 
	// Somewhat long, thus it is its own kernel rather than being part of 
	// "preprocess". When done, loss gradient w.r.t. 3D means has been
	// modified and gradient w.r.t. 3D covariance matrix has been computed.	
	computeCov2DCUDA << <(P + ONE_DIM_BLOCK_SIZE - 1) / ONE_DIM_BLOCK_SIZE, ONE_DIM_BLOCK_SIZE >> > (
		P,
		means3D,
		radii,
		cov3Ds,
		focal_x,
		focal_y,
		tan_fovx,
		tan_fovy,
		viewmatrix,
		dL_dconic,
		(float3*)dL_dmean3D,
		dL_dcov3D);

	// Propagate gradients for remaining steps: finish 3D mean gradients,
	// propagate color gradients to SH (if desireD), propagate 3D covariance
	// matrix gradients to scale and rotation.
	preprocessCUDA<NUM_CHANNELS> << < (P + ONE_DIM_BLOCK_SIZE - 1) / ONE_DIM_BLOCK_SIZE, ONE_DIM_BLOCK_SIZE >> > (
		P, D, M,
		(float3*)means3D,
		radii,
		shs,
		clamped,
		(glm::vec3*)scales,
		(glm::vec4*)rotations,
		scale_modifier,
		projmatrix,
		campos,
		(float3*)dL_dmean2D,
		(glm::vec3*)dL_dmean3D,
		dL_dcolor,
		dL_dcov3D,
		dL_dsh,
		dL_dscale,
		dL_drot);
}

template <
	bool USE_CONTRIBUTION_BITSET,
	bool WARP_REDUCE,
	bool BLOCK_REDUCE,
	bool ACTIVE_INTERSECTION_COMPACTION,
	bool BACKWARD_ACTIVE_INTERSECTION_SKIP>
void launchRenderCUDA(
	const dim3 grid, const dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	const uint32_t* compact_range_words,
	const uint32_t* compact_point_list,
	const uint32_t* original_intersection_ids,
	int W, int H,
	const float* bg_color,
	const float2* means2D,
	const float4* conic_opacity,
	const float* colors,
	const float* final_Ts,
	const uint32_t* n_contrib,
	const uint32_t* contribution_bitset,
	const bool* compute_locally,
	const float* dL_dpixels,
	float3* dL_dmean2D,
	float4* dL_dconic2D,
	float* dL_dopacity,
	float* dL_dcolors)
{
	renderCUDA<
		NUM_CHANNELS,
		USE_CONTRIBUTION_BITSET,
		WARP_REDUCE,
		BLOCK_REDUCE,
		ACTIVE_INTERSECTION_COMPACTION,
		BACKWARD_ACTIVE_INTERSECTION_SKIP><<<grid, block>>>(
			ranges,
			point_list,
			compact_range_words,
			compact_point_list,
			original_intersection_ids,
			W, H,
			bg_color,
			means2D,
			conic_opacity,
			colors,
			final_Ts,
			n_contrib,
			contribution_bitset,
			compute_locally,
			dL_dpixels,
			dL_dmean2D,
			dL_dconic2D,
			dL_dopacity,
			dL_dcolors);
}

void BACKWARD::render(
	const dim3 grid, const dim3 block,
	const uint2* ranges,
	const uint32_t* point_list,
	const uint32_t* compact_range_words,
	const uint32_t* compact_point_list,
	const uint32_t* original_intersection_ids,
	int W, int H,
	const float* bg_color,
	const float2* means2D,
	const float4* conic_opacity,
	const float* colors,
	const float* final_Ts,
	const uint32_t* n_contrib,
	const uint32_t* contribution_bitset,
	const bool* compute_locally,
	const float* dL_dpixels,
	float3* dL_dmean2D,
	float4* dL_dconic2D,
	float* dL_dopacity,
	float* dL_dcolors,
	bool warp_reduce,
	bool block_reduce,
	bool active_intersection_compaction,
	bool backward_active_intersection_skip)
{
	if (warp_reduce && block_reduce)
		throw std::runtime_error(
			"rasterizer warp and block backward reduction are mutually exclusive");
	if (active_intersection_compaction && contribution_bitset == nullptr)
		throw std::runtime_error(
			"active intersection compaction requires a contribution bitset");
	if (backward_active_intersection_skip && contribution_bitset == nullptr)
		throw std::runtime_error(
			"backward active intersection skip requires a contribution bitset");
	if (backward_active_intersection_skip && active_intersection_compaction)
		throw std::runtime_error(
			"backward active intersection skip and active intersection "
			"compaction are mutually exclusive");
	if (backward_active_intersection_skip && block_reduce)
		throw std::runtime_error(
			"backward active intersection skip does not support block reduction");

#define LAUNCH_RENDER(USE_BITSET, WARP, BLOCK, ACTIVE, BACKWARD_SKIP) \
	launchRenderCUDA<USE_BITSET, WARP, BLOCK, ACTIVE, BACKWARD_SKIP>( \
		grid, block, ranges, point_list, compact_range_words, \
		compact_point_list, original_intersection_ids, W, H, bg_color, \
		means2D, conic_opacity, colors, final_Ts, n_contrib, \
		contribution_bitset, compute_locally, dL_dpixels, dL_dmean2D, \
		dL_dconic2D, dL_dopacity, dL_dcolors)

	if (active_intersection_compaction && block_reduce)
		LAUNCH_RENDER(true, false, true, true, false);
	else if (active_intersection_compaction && warp_reduce)
		LAUNCH_RENDER(true, true, false, true, false);
	else if (active_intersection_compaction)
		LAUNCH_RENDER(true, false, false, true, false);
	else if (backward_active_intersection_skip && warp_reduce)
		LAUNCH_RENDER(true, true, false, false, true);
	else if (backward_active_intersection_skip)
		LAUNCH_RENDER(true, false, false, false, true);
	else if (contribution_bitset != nullptr && block_reduce)
		LAUNCH_RENDER(true, false, true, false, false);
	else if (block_reduce)
		LAUNCH_RENDER(false, false, true, false, false);
	else if (contribution_bitset != nullptr && warp_reduce)
		LAUNCH_RENDER(true, true, false, false, false);
	else if (contribution_bitset != nullptr)
		LAUNCH_RENDER(true, false, false, false, false);
	else if (warp_reduce)
		LAUNCH_RENDER(false, true, false, false, false);
	else
		LAUNCH_RENDER(false, false, false, false, false);

#undef LAUNCH_RENDER
}
