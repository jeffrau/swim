#include "common.hpp"
#include "model.hpp"

const vec3 a1 = vec3(0.0,0.5,0.5);
const vec3 a2 = vec3(0.5,0.0,0.5);
const vec3 a3 = vec3(0.5,0.5,0.0);

const vec3 Z[4] = {vec3(+1,+1,+1).normalized(),
		   vec3(+1,-1,-1).normalized(),
		   vec3(-1,+1,-1).normalized(),
		   vec3(-1,-1,+1).normalized()};
  
const vec3 X[4] = {vec3(-2,+1,+1).normalized(),
		   vec3(-2,-1,-1).normalized(),
		   vec3(+2,+1,-1).normalized(),
		   vec3(+2,-1,+1).normalized()};

const vec3 Y[4] = {Z[0].cross(X[0]),Z[1].cross(X[1]),
		   Z[2].cross(X[2]),Z[3].cross(X[3])};

const mat3 R[4] = {(mat3() << X[0], Y[0], Z[0]).finished(),
		   (mat3() << X[1], Y[1], Z[1]).finished(),
		   (mat3() << X[2], Y[2], Z[2]).finished(),
		   (mat3() << X[3], Y[3], Z[3]).finished()};

const complex w1 = cos(2*pi/3)+I*sin(2*pi/3);
const complex w2 = conjugate(w1);

const mat Gamma = (mat(4,4) << 
		   0,1,w1,w2,
		   1,0,w2,w1,
		   w1,w2,0,1,
		   w2,w1,1,0).finished();

const mat Zeta = -Gamma.conjugate();

const mat3 C3 = (mat3() <<
		 -0.5,-sqrt(3.0)/2.0,0,
		 +sqrt(3.0)/2.0,-0.5,0.0,
		 0.0,0.0,1.0).finished();
const mat3 C2a = (mat3() << 
		  -1,0,0,
		  0,+1,0,
		  0,0,-1
		  ).finished();
const mat3 C2b = C3*C2a*C3.transpose();
const mat3 C2c = C3.transpose()*C2a*C3;


const double tesla_to_meV = 0.05788382;


mat3 exchange_matrix(double  Qzz, double  Qpm,
		     complex Qpp, complex Qpz);

double yb_form_factor(double Q);

vector<vec3> splayed_fm(float64 t);

vector<vec3> gamma5(float64 phi);
vector<vec3> gamma5(float64 phi,float64 theta);

float64 splay_angle(vector<float64> Js);
vector<vec3> splayed_fm(vector<float64> Js);
vector<vec3> simple_fm(vec3 v);

