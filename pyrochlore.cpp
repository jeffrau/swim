#include "pyrochlore.hpp"


mat3 exchange_matrix(double  Qzz,
		     double  Qpm,
		     complex Qpp,
		     complex Qpz) {

  const double Xpp = std::real(Qpp);
  const double Ypp = std::imag(Qpp);

  const double Xpz = std::real(Qpz);
  const double Ypz = std::imag(Qpz);

  mat3 ret;
  ret <<
    +2.0*(-Qpm+Xpp),        -2.0*Ypp, +2.0*Xpz,
    -2.0*Ypp,        +2.0*(-Qpm-Xpp), -2.0*Ypz,
    +2.0*Xpz,               -2.0*Ypz,      Qzz;
  return ret;
}



double form0(double s,
	     double A,double a,
	     double B,double b,
	     double C,double c,
	     double D) {
  const double s2 = s*s;
  return A*exp(-a*s2) + B*exp(-b*s2) + C*exp(-c*s2) + D;
}

double form2(double s,
	     double A,double a,
	     double B,double b,
	     double C,double c,
	     double D) {
  const double s2 = s*s;
  return s2*form0(s,A,a,B,b,C,c,D);
}

double j0(double s) {
  const double A = +0.0416, a= +16.095;
  const double B = +0.2849,b= +7.8340;
  const double C = +0.6961, c= +2.6720;
  const double D = -0.0229;
  return form0(s,A,a,B,b,C,c,D);
}


double j2(double s) {
  const double A = 0.1570, a = 18.5550;
  const double B = 0.8484, b = 6.5400;
  const double C = 0.8880, c = 2.0370;
  const double D = 0.0318;
  return form2(s,A,a,B,b,C,c,D);
}

double j(double s) {
  const double g = 8.0/7.0;
  return j0(s) + (1.0 - 2.0/g)*j2(s);
}

double yb_form_factor(double Q) {
  const double s = Q/(4.0*pi);
  return j(s);
}




vector<vec3> splayed_fm(float64 t) {
  vector<vec3> mg(4);
  mg[0] =vec3(sin(t)/sqrt(2.0),sin(t)/sqrt(2.0),cos(t));
  mg[1] =vec3(-sin(t)/sqrt(2.0),sin(t)/sqrt(2.0),cos(t));
  mg[2] =vec3(sin(t)/sqrt(2.0),-sin(t)/sqrt(2.0),cos(t));
  mg[3] =vec3(-sin(t)/sqrt(2.0),-sin(t)/sqrt(2.0),cos(t));  
  vector<vec3> ml(4);
  ml[0] = R[0].transpose()*mg[0];
  ml[1] = R[1].transpose()*mg[1];
  ml[2] = R[2].transpose()*mg[2];
  ml[3] = R[3].transpose()*mg[3];
  return ml;  
}

vector<vec3> gamma5(float64 phi) {
  vector<vec3> m(4);
  m[0] = vec3(cos(phi),sin(phi),0.0);
  m[1] = vec3(cos(phi),sin(phi),0.0);
  m[2] = vec3(cos(phi),sin(phi),0.0);
  m[3] = vec3(cos(phi),sin(phi),0.0);
  return m;
}
vector<vec3> gamma5(float64 phi,float64 theta) {
  vector<vec3> m(4);
  m[0] = vec3(sin(theta)*cos(phi),sin(theta)*sin(phi),cos(theta));
  m[1] = vec3(sin(theta)*cos(phi),sin(theta)*sin(phi),cos(theta));
  m[2] = vec3(sin(theta)*cos(phi),sin(theta)*sin(phi),cos(theta));
  m[3] = vec3(sin(theta)*cos(phi),sin(theta)*sin(phi),cos(theta));
  return m;
}

float64 splay_angle(vector<float64> Js) {
  const float64 Jzz = Js[0];
  const float64 Jpm = Js[1];
  const float64 Jpp = Js[2];
  const float64 Jpz = Js[3];
  
  const float64 J1 = (+4*Jpm+2*Jpp+2*sqrt(2)*Jpz-Jzz)/3.0;
  const float64 J2 = (-4*Jpm+4*Jpp+4*sqrt(2)*Jpz+Jzz)/3.0;
  const float64 J3 = (-2*Jpm-4*Jpp+2*sqrt(2)*Jpz-Jzz)/3.0;
  const float64 J4 = (-2*Jpm+2*Jpp-sqrt(2)*Jpz-Jzz)/3.0;
  
  const float64 t = 0.5*atan(
			    sqrt(8)*J3/(2*J1+2*J2+J3-2*J4)
			    );
  return t;
}
vector<vec3> splayed_fm(vector<float64> Js) {
  return splayed_fm(splay_angle(Js));
}

vector<vec3> simple_fm(vec3 v) {
  vector<vec3> ret(4);
  for (int is = 0; is < 4; is++) {
    ret[is] = v/v.norm();
  }
  return ret;
}

