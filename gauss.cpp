/**
 * @file gauss.cpp
 * @brief Метод Гаусса: без выбора, по столбцу, по строке, по всей матрице.
 */
#include "slau.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace
{
    void eliminate_column(double *a, double *b, int n, int k)
    {
        const double *row_k = a + idx(k, 0, n);
        const double pivot = row_k[k];
        for (int i = k + 1; i < n; i++)
        {
            double *row_i = a + idx(i, 0, n);
            const double factor = row_i[k] / pivot;
            row_i[k] = 0.0;
            if (factor == 0.0)
                continue;                       
            const double *src = row_k + k + 1;
            const double *end = row_k + n;
            double *dst = row_i + k + 1;
            while (src != end)
                *dst++ -= factor * *src++;
            b[i] -= factor * b[k];
        }
    }

    void swap_columns(double *a, int n, int p, int q)
    {
        if (p == q)
            return;
        for (int i = 0; i < n; i++)
            std::swap(a[idx(i, p, n)], a[idx(i, q, n)]);
    }

    void swap_rows(double *a, double *b, int n, int p, int q, int from)
    {
        if (p == q)
            return;
        std::swap_ranges(a + idx(p, from, n), a + idx(p, n, n), a + idx(q, from, n));
        std::swap(b[p], b[q]);
    }

   
    void restore_order(const std::vector<double> &y, const std::vector<int> &col_order, double *x, int n)
    {
        for (int k = 0; k < n; k++)
            x[col_order[k]] = y[k];
    }
}

int gauss_no_pivot(double *a, double *b, double *x, int n)
{
    const double eps = pivot_eps(a, n);
    for (int k = 0; k < n - 1; k++)
    {
        if (std::fabs(a[idx(k, k, n)]) <= eps)
            return SOLVE_SINGULAR;             
        eliminate_column(a, b, n, k);
    }
    return back_substitution(a, b, x, n, eps);
}

int gauss_column_pivot(double *a, double *b, double *x, int n)
{
    const double eps = pivot_eps(a, n);
    for (int k = 0; k < n - 1; k++)
    {
        
        int p = k;
        double best = std::fabs(a[idx(k, k, n)]);
        for (int i = k + 1; i < n; i++)
        {
            const double v = std::fabs(a[idx(i, k, n)]);
            if (v > best)
            {
                best = v;
                p = i;
            }
        }
        if (best <= eps)
            return SOLVE_SINGULAR;              

        swap_rows(a, b, n, k, p, k);
        eliminate_column(a, b, n, k);
    }
    return back_substitution(a, b, x, n, eps);
}

int gauss_row_pivot(double *a, double *b, double *x, int n)
{
    const double eps = pivot_eps(a, n);
    std::vector<int> col_order(n);
    std::iota(col_order.begin(), col_order.end(), 0);

    for (int k = 0; k < n - 1; k++)
    {
        const double *row_k = a + idx(k, 0, n);
        int q = k;
        double best = std::fabs(row_k[k]);
        for (int j = k + 1; j < n; j++)
        {
            const double v = std::fabs(row_k[j]);
            if (v > best)
            {
                best = v;
                q = j;
            }
        }
        if (best <= eps)
            return SOLVE_SINGULAR;             

        swap_columns(a, n, k, q);
        std::swap(col_order[k], col_order[q]);  
        eliminate_column(a, b, n, k);
    }

    std::vector<double> y(n);
    const int status = back_substitution(a, b, y.data(), n, eps);
    if (status == SOLVE_OK)
        restore_order(y, col_order, x, n);
    return status;
}

int gauss_full_pivot(double *a, double *b, double *x, int n)
{
    const double eps = pivot_eps(a, n);
    std::vector<int> col_order(n);
    std::iota(col_order.begin(), col_order.end(), 0);

    for (int k = 0; k < n - 1; k++)
    {
       
        int p = k, q = k;
        double best = -1.0;
        for (int i = k; i < n; i++)
        {
            const double *row = a + idx(i, 0, n);
            const double *end = row + n;
            for (const double *it = row + k; it != end; ++it)
            {
                const double v = std::fabs(*it);
                if (v > best)
                {
                    best = v;
                    p = i;
                    q = static_cast<int>(it - row);
                }
            }
        }
        if (best <= eps)
            return SOLVE_SINGULAR;              

        swap_rows(a, b, n, k, p, 0);
        swap_columns(a, n, k, q);
        std::swap(col_order[k], col_order[q]);
        eliminate_column(a, b, n, k);
    }

    std::vector<double> y(n);
    const int status = back_substitution(a, b, y.data(), n, eps);
    if (status == SOLVE_OK)
        restore_order(y, col_order, x, n);
    return status;
}

int gauss_full_pivot_indexed(double *a, double *b, double *x, int n)
{
    const double eps = pivot_eps(a, n);
    std::vector<int> col_order(n);
    std::iota(col_order.begin(), col_order.end(), 0);

    for (int k = 0; k < n - 1; k++)
    {
        int p = k, q = k;
        double best = -1.0;
        for (int i = k; i < n; i++)
            for (int j = k; j < n; j++)
                if (std::fabs(a[i * n + j]) > best)
                {
                    best = std::fabs(a[i * n + j]);
                    p = i;
                    q = j;
                }
        if (best <= eps)
            return SOLVE_SINGULAR;

        for (int j = 0; j < n; j++)
            std::swap(a[k * n + j], a[p * n + j]);
        std::swap(b[k], b[p]);
        for (int i = 0; i < n; i++)
            std::swap(a[i * n + k], a[i * n + q]);
        std::swap(col_order[k], col_order[q]);

        for (int i = k + 1; i < n; i++)
        {
            const double factor = a[i * n + k] / a[k * n + k];
            a[i * n + k] = 0.0;
            for (int j = k + 1; j < n; j++)
                a[i * n + j] -= factor * a[k * n + j];
            b[i] -= factor * b[k];
        }
    }

    std::vector<double> y(n);
    const int status = back_substitution(a, b, y.data(), n, eps);
    if (status == SOLVE_OK)
        restore_order(y, col_order, x, n);
    return status;
}
