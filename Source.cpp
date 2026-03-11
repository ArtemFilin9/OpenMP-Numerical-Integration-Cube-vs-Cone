#include <iostream>
#include <iomanip>
#include <omp.h>
#include <cmath>

using namespace std;

#define CUBE \
for (int i = 0; i < N; ++i) { \
    double x = h * (i + 0.5); \
    for (int j = 0; j < N; ++j) { \
        double y = h * (j + 0.5); \
        for (int k = 0; k < N; ++k) { \
            double z = h * (k + 0.5); \
            sum += f3(x, y, z); \
        } \
    } \
}

#define CONUS \
for (int i = 0; i < N; ++i) { \
    double x = h * i; \
    int NminI = N - i; \
    int NminI2 = NminI * NminI; \
    for (int j = -NminI; j <= NminI; ++j) { \
        int j2 = j * j; \
        int sqr = static_cast<int>(sqrt(NminI2 - j2)); \
        double y = h * j; \
        for (int k = -sqr; k <= sqr; ++k) { \
            double z = h * k; \
            sum += f3(x, y, z); \
        } \
    } \
}

double f3(double x, double y, double z) {
    return 1.0 / (2.0 + sin(x * x + y * y) * cos(z));
}

double cube_sum(int N, string schedule) {
    double h = 1.0 / N;
    double sum = 0.0;

    if (schedule == "static") {
        #pragma omp parallel for reduction(+:sum) schedule(static)
        CUBE
    }
    else if (schedule == "dynamic") {
        #pragma omp parallel for reduction(+:sum) schedule(dynamic)
        CUBE
    }
    else {
        #pragma omp parallel for reduction(+:sum)
        CUBE
    }

    return h * h * h * sum;
}

double conus_sum(int N, string schedule) {
    double h = 1.0 / N;
    double sum = 0.0;

    if (schedule == "static") {
        #pragma omp parallel for reduction(+:sum) schedule(static)
        CONUS
    }
    else if (schedule == "dynamic") {
        #pragma omp parallel for reduction(+:sum) schedule(dynamic)
        CONUS
    }
    else {
        #pragma omp parallel for reduction(+:sum)
        CONUS
    }

    return h * h * h * sum;
}

pair<double, double> time_n_res(int num_threads, string schedule, int N, double (*func)(int, string)) {
    omp_set_num_threads(num_threads);
    double start = omp_get_wtime();
    double res = func(N, schedule);
    double end = omp_get_wtime();
    return make_pair(end - start, res);
};

void output(double (*func)(int, string), int N, string (&schedule_a)[3], int m_threads) {
    // Последовательное выполнение (1 поток)
    pair<double, double> result_1th = time_n_res(1, "static", N, func);
    cout << "Последовательно: время = " << result_1th.first << " с, результат = "
        << result_1th.second << endl;

    // Параллельное выполнение для трёх режимов
    for (int j = 0; j < 3; ++j) {
        pair<double, double> result_par = time_n_res(m_threads, schedule_a[j], N, func);
        double speed_inc = result_1th.first / result_par.first;
        double effectiveness = speed_inc / m_threads;
        cout << "Режим " << setw(8) << schedule_a[j] << ": время = " << result_par.first
            << " с, ускорение = " << speed_inc << ", эффективность = " << effectiveness << endl;
    }
}

int main() {
    setlocale(LC_ALL, "Russian");
    int N_arr[] = {1000, 1500, 2000};
    string schedule_arr[] = { "default", "static", "dynamic" };

    int max_threads = omp_get_max_threads();
    cout << "Максимальное число потоков: " << max_threads << endl;
    
    for (int i = 0; i < 3; ++i ) {
        cout << "\n--- N = " << N_arr[i] << " ---\n";

        cout << "\n--- Куб ---\n";
        output(cube_sum, N_arr[i], schedule_arr, max_threads);

        cout << "\n--- Конус ---\n";
        output(conus_sum, N_arr[i], schedule_arr, max_threads);
    }
    return 0;
}