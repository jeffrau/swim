#include "ewald.hpp"

mat3 outer_product(const vec3 n,const vec3 m) {
  return (mat3() <<
	  n.x()*m.x(),n.x()*m.y(),n.x()*m.z(),
	  n.y()*m.x(),n.y()*m.y(),n.y()*m.z(),
	  n.z()*m.x(),n.z()*m.y(),n.z()*m.z()).finished();    
}

mat3 ewald_S(const double lambda,const vec3 R) {
  const double r = R.norm();
  const double r2 = pow(r,2);
  const double r3 = pow(r,3);
  const vec3 n = R/r;

  const double lambda2 = pow(lambda,2);
  
  const double erfc0 = erfc(lambda*r);
  const double exp0 = 2.0*lambda*exp(-lambda2*r2)/sqrt(pi);

  const double S1 = (exp0 + erfc0/r)/r2;    
  const double S2 = (2.0*lambda2 + 3.0/r2)*exp0 + 3.0*erfc0/r3;

  const mat3 nn = outer_product(n,n);
  
  return (S1*mat3::Identity() - S2*nn);
}

mat3 ewald_K(const double lambda,const vec3 Q,const vec3 approach) {
  const double q  = Q.norm();
  const double x  = q/(2.0*lambda);
  const vec3 n  = (q < tol ? approach.normalized() : Q/q);
  const mat3 nn = outer_product(n,n);  
  return nn*exp(-x*x);
}

ewald::ewald(){}
ewald::ewald(spin_model<mat3,vec3> model,	     
	     double lambda,int cutoff) : model(model), cutoff(cutoff), lambda(lambda) {

  const unit_cell& cell = model.cell;
  const int ns = cell.sites.size();
  const int nl = 2*cutoff+1;

  table.resize(nl);
  for (int i1 = 0; i1 < nl; i1++) {
    table[i1].resize(nl);
    for (int i2 = 0; i2 < nl; i2++) {
      table[i1][i2].resize(nl);
      for (int i3 = 0; i3 < nl; i3++) {
	table[i1][i2][i3].resize(ns);
	for (int is = 0; is < ns; is++) {
	  table[i1][i2][i3][is].resize(ns);
	}
      }
    }
  }

  for (int alpha = 0; alpha < ns; alpha++) {
    for (int beta = 0; beta < ns; beta++) {      
      const vec3 ds = cell.sites[alpha]-cell.sites[beta]; 
      for (int i1 = -cutoff; i1 <= cutoff; i1++) {
	for (int i2 = -cutoff; i2 <= cutoff; i2++) {
	  for (int i3 = -cutoff; i3 <= cutoff; i3++) {    
	    const vec3 R  = cell.a1*i1 + cell.a2*i2 + cell.a3*i3;
	    const int k1 = i1+cutoff, k2 =  i2+cutoff, k3 = i3+cutoff;
	    table[k1][k2][k3][alpha][beta] = ewald_S(lambda,R+ds);
	  }
	}
      }        
    }
  }
    
}

mat3c ewald::eval(int alpha,int beta,vec3 q) {
  if (q.norm() < tol) {
    return eval(alpha,beta,q,vec3(0,0,0));
  }
  return eval(alpha,beta,q,q/q.norm());
}


mat3c ewald::eval(int alpha,int beta,vec3 q,vec3 approach) {
  const unit_cell& cell = model.cell;

  const int ns = cell.sites.size();  

  // Reciprocal axes use the oriented determinant, the Ewald prefactor
  // uses the physical volume independent of the order of the axes.
  const double vol = std::abs(model.cell.volume());

  mat3c P = -4.0*pow(lambda,3)/3.0/sqrt(pi)*(alpha == beta ? 1.0 : 0.0)*mat3::Identity();
  
  const vec3 ds = cell.sites[alpha] - cell.sites[beta];
  
  for (int i1 = -cutoff; i1 <= cutoff; i1++) {
    for (int i2 = -cutoff; i2 <= cutoff; i2++) {
      for (int i3 = -cutoff; i3 <= cutoff; i3++) {    	
	const vec3 R  = i1*cell.a1 + i2*cell.a2 + i3*cell.a3;
	const vec3 G  = i1*cell.b1 + i2*cell.b2 + i3*cell.b3;
	const vec3 dq = q-G;
	if (vec3(i1,i2,i3).norm() < cutoff) {
	  P += 4.0*pi/vol*ewald_K(lambda,dq,approach)*exp(I*dq.dot(ds));
	  if ((R+ds).norm() > tol) {
	    const int k1 = i1+cutoff, k2 =  i2+cutoff, k3 = i3+cutoff;
	    // -q since alpha/beta swapped in ds
	    P += table[k1][k2][k3][alpha][beta]*exp(-I*q.dot(R)); 
	  }
	}	
      }
    }
  }
  const double scale = D0/pow(cell.units,3);
  return cell.frames[alpha].transpose()*P*cell.frames[beta]*scale;  
}
